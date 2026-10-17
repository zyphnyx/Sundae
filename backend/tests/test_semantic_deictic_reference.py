"""Ungrounded deictic document scope: independent warranty and committee queries."""
import pytest

from app.services.semantic_query_planner import (
    AuthorizedDocument, SemanticPlannerError, parse_semantic_decision,
)
from tests.test_semantic_query_planner import _planner_payload


DOCUMENTS = (
    AuthorizedDocument(id='warranty-doc', name='Warranty Guide.pdf', status='ready',
                       active_ingestion_run_id='warranty-run'),
    AuthorizedDocument(id='committee-doc', name='Committee Roster.pdf', status='ready',
                       active_ingestion_run_id='committee-run'),
)


def deictic_payload(query, **overrides):
    payload = _planner_payload(
        standalone_query=query, retrieval_query=query, subject='Model X',
        document_ids=['committee-doc'], document_reference={'kind': 'deictic', 'text': None},
        requested_fields=[{'key': 'answer', 'description': 'Requested fact', 'required': True}],
        scope={'subject': 'Model X'},
    )
    payload.update(overrides)
    return payload


@pytest.mark.parametrize('query,subject', [
    ('What is the warranty period for Model X?', 'Model X'),
    ('ใครเป็นประธานกรรมการจัดซื้อ?', 'กรรมการจัดซื้อ'),
])
def test_hallucinated_deictic_scope_is_removed_for_factual_questions(query, subject):
    payload = deictic_payload(query, subject=subject, scope={'subject': subject})
    decision = parse_semantic_decision(payload, user_query=query, authorized_documents=DOCUMENTS)
    assert decision.document_reference_kind == 'none'
    assert decision.document_reference_text is None
    assert decision.document_ids == ()
    assert decision.subject == subject and decision.scope == {'subject': subject}
    assert decision.standalone_query == query and decision.retrieval_query == query
    assert decision.requested_fields[0].key == 'answer' and decision.requested_fields[0].required


@pytest.mark.parametrize('query', [
    'เอกสารนี้เกี่ยวกับอะไร',
    'Summarize this document',
    'What is the warranty in the attached file?',
    'Summarize attached PDF',
    'Show this deck',
    'Explain this one',
    'What is listed here?',
    'สรุปเอกสารนั้น',
    'สรุปเอกสารดังกล่าว',
    'สรุปเอกสารที่แนบ',
    'สรุปไฟล์นี้',
    'สรุปไฟล์นั้น',
    'สรุปไฟล์ดังกล่าว',
    'สรุปไฟล์ที่แนบ',
    'สรุปฉบับนี้',
    'สรุปฉบับนั้น',
    'สรุปฉบับดังกล่าว',
    'สรุป PDF นี้',
    'สรุป deck นั้น',
    'มีอะไรในนี้',
])
def test_actual_deictic_wording_clarifies_without_selected_context(query):
    decision = parse_semantic_decision(
        deictic_payload(query), user_query=query, authorized_documents=DOCUMENTS,
    )
    assert decision.document_reference_kind == 'deictic'
    # Intentional contract change: a model guess is not trusted UI selection.
    assert decision.document_ids == ()
    assert decision.intent == 'clarify' and decision.clarification_reason == 'multiple_documents'


def test_deictic_summary_intent_is_preserved():
    query = 'Summarize this document'
    decision = parse_semantic_decision(
        deictic_payload(query, intent='document_overview', operation='summarize', answer_shape='summary'),
        user_query=query, authorized_documents=DOCUMENTS, selected_document_ids=('committee-doc',),
    )
    assert decision.intent == 'document_overview' and decision.document_reference_kind == 'deictic'


@pytest.mark.parametrize('query', [
    "What is this year's warranty period?",
    'What is the warranty in this filename registry?',
    'What is the warranty for the Everywhere model?',
])
def test_non_deictic_words_do_not_preserve_arbitrary_scope(query):
    decision = parse_semantic_decision(
        deictic_payload(query), user_query=query, authorized_documents=DOCUMENTS,
    )
    assert decision.document_reference_kind == 'none' and decision.document_ids == ()


def test_model_rewrite_cannot_supply_missing_deictic_reference():
    query = 'What is the warranty period for Model X?'
    payload = deictic_payload('What is the warranty in this document?')
    decision = parse_semantic_decision(payload, user_query=query, authorized_documents=DOCUMENTS)
    assert decision.document_reference_kind == 'none' and decision.document_ids == ()


def test_sanitizing_deictic_does_not_discard_literal_named_document_scope():
    query = 'What is the warranty period in Warranty Guide.pdf?'
    decision = parse_semantic_decision(
        deictic_payload(query, document_ids=['warranty-doc'], scope={'document': DOCUMENTS[0].name}),
        user_query=query, authorized_documents=DOCUMENTS,
    )
    assert decision.document_reference_kind == 'none'
    assert decision.document_ids == ('warranty-doc',)


def test_single_authorized_document_keeps_existing_selection_policy():
    query = 'What is the warranty period for Model X?'
    decision = parse_semantic_decision(
        deictic_payload(query), user_query=query, authorized_documents=DOCUMENTS[1:],
    )
    assert decision.document_reference_kind == 'none'
    assert decision.document_ids == ('committee-doc',)


def test_reference_sanitization_cannot_hide_unauthorized_document_selection():
    query = 'What is the warranty period for Model X?'
    with pytest.raises(SemanticPlannerError, match='unauthorized_document_id'):
        parse_semantic_decision(
            deictic_payload(query, document_ids=['foreign-doc']),
            user_query=query, authorized_documents=DOCUMENTS,
        )


@pytest.mark.parametrize('query', ['What is the warranty period?', 'Summarize this document'])
def test_non_named_reference_text_still_requires_empty_value(query):
    with pytest.raises(SemanticPlannerError, match='unexpected_document_reference_text'):
        parse_semantic_decision(
            deictic_payload(query, document_reference={'kind': 'deictic', 'text': 'invented wording'}),
            user_query=query, authorized_documents=DOCUMENTS,
        )
