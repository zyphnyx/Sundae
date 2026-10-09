"""UNANCHORED_DOCUMENT_ID_NARROWING: independent relay and orchard questions."""
import pytest

from app.services.semantic_query_planner import AuthorizedDocument, SemanticPlannerError, parse_semantic_decision
from tests.test_semantic_query_planner import _planner_payload


DOCUMENTS = (
    AuthorizedDocument(id="relay-doc", name="Relay Handbook.pdf", status="ready", active_ingestion_run_id="relay-run"),
    AuthorizedDocument(id="orchard-doc", name="Orchard Register.pdf", status="ready", active_ingestion_run_id="orchard-run"),
)
QUESTIONS = [
    ("What is the synthetic relay maintenance window?", "Synthetic Relay", "window"),
    ("How many orchard committee members are listed?", "Orchard Committee", "total"),
]


@pytest.mark.parametrize("question,subject,field", QUESTIONS)
@pytest.mark.parametrize("kind", ["none", "topical"])
def test_unanchored_selection_keeps_authorized_content_search_open(question, subject, field, kind):
    payload = _planner_payload(standalone_query=question, retrieval_query=question, subject=subject,
        document_ids=["orchard-doc"], document_reference={"kind": kind, "text": None},
        requested_fields=[{"key": field, "description": field, "required": True}], scope={"subject": subject})
    decision = parse_semantic_decision(payload, user_query=question, authorized_documents=DOCUMENTS)
    assert decision.document_ids == ()
    assert decision.subject == subject and decision.scope == {"subject": subject}
    assert decision.requested_fields[0].key == field and decision.requested_fields[0].required


@pytest.mark.parametrize("document", DOCUMENTS)
def test_explicit_file_scope_still_preserves_selected_document(document):
    question = f"What are the required items in {document.name}?"
    payload = _planner_payload(standalone_query=question, document_ids=[document.id],
        scope={"document": document.name})
    decision = parse_semantic_decision(payload, user_query=question, authorized_documents=DOCUMENTS)
    assert decision.document_ids == (document.id,)


def test_single_authorized_document_can_still_be_selected():
    payload = _planner_payload(document_ids=["relay-doc"])
    decision = parse_semantic_decision(payload, user_query=payload["standalone_query"], authorized_documents=DOCUMENTS[:1])
    assert decision.document_ids == ("relay-doc",)


def test_discarding_unanchored_selection_cannot_hide_unauthorized_access():
    payload = _planner_payload(document_ids=["foreign-doc"])
    with pytest.raises(SemanticPlannerError, match="unauthorized_document_id"):
        parse_semantic_decision(payload, user_query=payload["standalone_query"], authorized_documents=DOCUMENTS)
