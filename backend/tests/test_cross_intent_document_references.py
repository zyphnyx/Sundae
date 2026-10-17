"""INTENT_SCOPED_DEICTIC_DOCUMENT_LEAK: synthetic selected manual contexts."""
import pytest
from app.services.semantic_query_planner import AuthorizedDocument, parse_semantic_decision, SemanticPlannerError
from app.services.query_orchestrator import build_semantic_query_plan
from tests.test_semantic_query_planner import _planner_payload


DOCUMENTS = tuple(AuthorizedDocument(id=f'manual-{i}', name=title, status='ready', active_ingestion_run_id=f'run-{i}')
                  for i, title in enumerate(('Orchard Irrigation Guide.pdf', 'Workshop Ventilation Manual.pdf')))


@pytest.mark.parametrize('intent', ['fact_qa', 'section_lookup', 'document_overview'])
@pytest.mark.parametrize('selected', ['manual-0', 'manual-1'])
def test_explicit_selected_deictic_context_is_authoritative_across_intents(intent, selected):
    query = 'Explain article 5 in this document.'
    payload = _planner_payload(intent=intent, document_ids=['manual-0'],
        document_reference={'kind': 'deictic', 'text': None})
    decision = parse_semantic_decision(payload, user_query=query, authorized_documents=DOCUMENTS,
                                       selected_document_ids=(selected,))
    assert decision.document_ids == (selected,) and decision.intent == intent


@pytest.mark.parametrize('intent', ['section_lookup', 'document_overview'])
def test_unanchored_non_fact_selection_is_cleared(intent):
    payload = _planner_payload(intent=intent, document_ids=['manual-1'],
        scope={'document': DOCUMENTS[1].name})
    decision = parse_semantic_decision(payload, user_query='Explain article 5 about equipment.',
                                       authorized_documents=DOCUMENTS)
    assert decision.document_ids == ()
    assert 'document' not in decision.scope


@pytest.mark.parametrize('intent', ['fact_qa', 'section_lookup', 'document_overview'])
def test_ambiguous_deictic_request_never_uses_model_guess(intent):
    payload = _planner_payload(intent=intent, document_ids=['manual-1'],
        document_reference={'kind': 'deictic', 'text': None})
    decision = parse_semantic_decision(payload, user_query='Explain this document.', authorized_documents=DOCUMENTS)
    assert decision.intent == 'clarify' and decision.document_ids == ()


def test_selected_document_context_is_still_authorized():
    with pytest.raises(SemanticPlannerError):
        parse_semantic_decision(_planner_payload(document_ids=[]), user_query='Explain this document.',
            authorized_documents=DOCUMENTS, selected_document_ids=('foreign-document',))


@pytest.mark.asyncio
async def test_selected_context_reaches_orchestrator_without_summary_ambiguity():
    async def planner(**kwargs):
        payload = _planner_payload(intent='document_overview', document_ids=['manual-0'],
            document_reference={'kind': 'deictic', 'text': None})
        return parse_semantic_decision(payload, user_query=kwargs['user_query'],
            authorized_documents=kwargs['authorized_documents'], selected_document_ids=kwargs['selected_document_ids'])
    plan = await build_semantic_query_plan('Summarize this document.', organization_id='org', bot_id='bot',
        authorized_documents=DOCUMENTS, semantic_plan_fn=planner, selected_document_ids=('manual-1',))
    assert plan.resolved_documents == (DOCUMENTS[1],) and plan.clarification_reason is None


@pytest.mark.parametrize('intent', ['fact_qa', 'section_lookup', 'document_overview'])
@pytest.mark.parametrize('selected', ['manual-0', 'manual-1'])
def test_explicit_selection_anchors_non_deictic_content(intent, selected):
    decision = parse_semantic_decision(_planner_payload(intent=intent, document_ids=['manual-0']),
        user_query='Explain equipment maintenance.', authorized_documents=DOCUMENTS,
        selected_document_ids=(selected,))
    assert decision.document_ids == (selected,)


@pytest.mark.parametrize('intent', ['fact_qa', 'section_lookup', 'document_overview'])
def test_sole_document_selection_remains_compatible(intent):
    decision = parse_semantic_decision(_planner_payload(intent=intent, document_ids=['manual-0']),
        user_query='Explain equipment maintenance.', authorized_documents=DOCUMENTS[:1])
    assert decision.document_ids == ('manual-0',)
