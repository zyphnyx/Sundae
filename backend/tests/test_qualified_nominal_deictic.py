"""QUALIFIED_NOMINAL_DEICTIC_OVERCLARIFICATION: nursery/factory titles."""
import pytest
from app.services.semantic_query_planner import parse_semantic_decision
from app.services.query_orchestrator import build_semantic_query_plan
from app.services.title_identity import matching_document_ids
from tests.test_title_identity import _document
from tests.test_semantic_query_planner import _planner_payload


TITLES = ['คู่มือการดูแลโรงเพาะชำ', 'ร่างข้อกำหนดการตรวจโรงงาน']


def documents(title):
    return (_document('target', 'opaque-target.pdf', title),
            _document('other', 'opaque-other.pdf', 'Unrelated Warehouse Handbook'))


@pytest.mark.parametrize('title', TITLES)
@pytest.mark.parametrize('intent', ['clarify', 'section_lookup'])
def test_qualified_classifier_clears_model_deictic_and_guess(title, intent):
    query = title + 'ฉบับนี้มีข้อกำหนดอะไรบ้าง'
    decision = parse_semantic_decision(_planner_payload(intent=intent,
        clarification_reason='multiple_documents' if intent == 'clarify' else None,
        document_ids=['other'], document_reference={'kind': 'deictic', 'text': None}),
        user_query=query, authorized_documents=documents(title))
    assert decision.document_reference_kind == 'none' and decision.document_ids == ()


@pytest.mark.parametrize('title', TITLES)
@pytest.mark.parametrize('operation,shape,expected', [('extract', 'scalar', 'FACT_QA'),
                                                    ('summarize', 'summary', 'DOCUMENT_SUMMARY')])
@pytest.mark.parametrize('reason', ['multiple_documents', 'document_not_found', 'document_reference_unproven'])
@pytest.mark.asyncio
async def test_unique_exact_title_recovers_content_intent(title, operation, shape, expected, reason):
    docs = documents(title)
    query = title + 'ฉบับนี้มีข้อกำหนดอะไรบ้าง'
    payload = _planner_payload(intent='clarify', operation=operation, answer_shape=shape,
        clarification_reason=reason, document_ids=['other'],
        document_reference={'kind': 'deictic', 'text': None})
    async def planner(**kwargs):
        return parse_semantic_decision(payload, user_query=query, authorized_documents=docs)
    assert matching_document_ids(query, docs) == ('target',)
    plan = await build_semantic_query_plan(query, organization_id='org', bot_id='bot',
        authorized_documents=docs, semantic_plan_fn=planner)
    assert plan.clarification_reason is None and plan.direct_answer is None
    assert plan.effective_classification.intent.value == expected
    assert plan.resolved_documents == (docs[0],)


@pytest.mark.parametrize('query', ['เอกสารนี้', 'ไฟล์นี้', 'เอกสารฉบับนี้', 'ไฟล์ฉบับนี้', 'สรุปฉบับนี้',
    'ในฉบับนี้', 'ฉบับนี้เกี่ยวกับอะไร', 'this document', 'the attached file', 'อธิบายฉบับนั้น'])
def test_bare_deictic_never_becomes_topic_retrieval(query):
    decision = parse_semantic_decision(_planner_payload(document_ids=['other'],
        document_reference={'kind': 'deictic', 'text': None}), user_query=query,
        authorized_documents=documents(TITLES[0]))
    assert decision.intent == 'clarify' and decision.clarification_reason == 'multiple_documents'
    assert decision.document_ids == ()


@pytest.mark.asyncio
@pytest.mark.parametrize('title', TITLES)
async def test_unique_title_does_not_override_non_document_clarification(title):
    docs = documents(title)
    query = title + ' มีข้อมูลอะไร'
    async def planner(**kwargs):
        return parse_semantic_decision(_planner_payload(intent='clarify',
            clarification_reason='application_category', document_ids=[],
            document_reference={'kind': 'named', 'text': title}), user_query=query, authorized_documents=docs)
    plan = await build_semantic_query_plan(query, organization_id='org', bot_id='bot',
        authorized_documents=docs, semantic_plan_fn=planner)
    assert plan.clarification_reason == 'application_category'
