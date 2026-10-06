"""Semantic document descriptions retrieve content without fabricated identity."""
from copy import deepcopy

import pytest

from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import SemanticPlannerError, parse_semantic_decision
from tests.test_semantic_query_planner import _planner_payload
from tests.test_title_identity import _document

DOMAINS = (
    ("Harbor Crane Inspection Guide", "How often must quay cranes be inspected?", "harbor crane inspection practices"),
    ("คู่มือการให้น้ำสวนผลไม้", "ต้องให้น้ำต้นกล้าสวนผลไม้ทุกกี่วัน", "แนวทางการให้น้ำต้นกล้าสวนผลไม้"),
)


async def _plan(question, payload, documents):
    async def planner(**kwargs):
        return parse_semantic_decision(payload, user_query=question, authorized_documents=documents)
    return await build_semantic_query_plan(question, organization_id="synthetic-org", bot_id="synthetic-bot",
        authorized_documents=documents, semantic_plan_fn=planner)


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
async def test_inferred_inventory_name_does_not_crash_or_lock_factual_retrieval(title, question, topic):
    first = _document("doc-1", "opaque-upload.pdf", title)
    other = _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2")
    payload = _planner_payload(standalone_query=question, retrieval_query=question,
        document_ids=[first.id], scope={"document": title, "season": "dry"},
        document_reference={"kind": "named", "text": title},
        qualifiers=[{"kind": "condition", "key": "status", "value": "retired", "excluded": True}])
    original = deepcopy(payload)
    plan = await _plan(question, payload, (first, other))
    assert plan.direct_answer is None
    assert plan.resolved_documents == (first, other)
    assert "document" not in plan.answer_spec.scope
    assert plan.answer_spec.scope["season"] == "dry"
    assert plan.answer_spec.qualifiers[0].value == "retired"
    assert "exclude:retired" in plan.answer_spec.filters
    assert plan.retrieval_query == question
    assert payload == original


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
@pytest.mark.parametrize("reference_kind", ("named", "topical"))
async def test_descriptive_summary_uses_authorized_overview_scope(title, question, topic, reference_kind):
    documents = (_document("doc-1", "opaque-upload.pdf", title),
                 _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2"))
    query = "Summarize " + topic
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, subject=topic, scope={"document": topic},
        document_ids=[documents[0].id], document_reference={"kind": reference_kind,
            "text": topic if reference_kind == "named" else None})
    plan = await _plan(query, payload, documents)
    assert plan.direct_answer is None and plan.clarification_reason is None
    assert plan.resolved_documents == documents
    assert "document" not in plan.answer_spec.scope
    assert plan.retrieval_query == query


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
async def test_unnamed_descriptive_summary_does_not_require_an_identity(title, question, topic):
    documents = (_document("doc-1", "opaque-upload.pdf", title),
                 _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2"))
    query = "Summarize " + topic
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, subject=topic, scope={},
        document_ids=[documents[0].id], document_reference={"kind": "none", "text": None})
    plan = await _plan(query, payload, documents)
    assert plan.direct_answer is None and plan.resolved_documents == documents


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
async def test_quoted_unknown_identity_still_clarifies(title, question, topic):
    query = f'Summarize "{topic}"'
    documents = (_document("doc-1", "opaque-upload.pdf", title),)
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, subject=topic, scope={"document": topic},
        document_ids=[documents[0].id], document_reference={"kind": "named", "text": topic})
    plan = await _plan(query, payload, documents)
    assert plan.answer_contract.value == "CLARIFY" and plan.clarification_reason == "document_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
async def test_actual_written_title_wins_over_an_inferred_inventory_name(title, question, topic):
    intended = _document("doc-1", "opaque-upload.pdf", title)
    guessed = _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2")
    query = f'Summarize "{title}"'
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=guessed.title_identities[0].title, retrieval_query=guessed.title_identities[0].title,
        subject=guessed.title_identities[0].title, scope={"document": title},
        document_ids=[guessed.id], document_reference={"kind": "named", "text": guessed.title_identities[0].title})
    plan = await _plan(query, payload, (intended, guessed))
    assert plan.direct_answer is None and plan.resolved_documents == (intended,)
    assert plan.standalone_query == query and plan.retrieval_query == query
    assert plan.answer_subject is None


@pytest.mark.parametrize("title,question,topic", DOMAINS)
def test_inferred_name_cannot_hide_unauthorized_ids(title, question, topic):
    document = _document("doc-1", "opaque-upload.pdf", title)
    payload = _planner_payload(document_ids=["other-org-document"],
        document_reference={"kind": "named", "text": title})
    with pytest.raises(SemanticPlannerError, match="unauthorized_document_id"):
        parse_semantic_decision(payload, user_query=question, authorized_documents=(document,))


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ("missing-harbor.pdf", "missing-orchard.docx"))
async def test_missing_filename_remains_an_explicit_identity(filename):
    query = "Summarize " + filename
    documents = (_document("doc-1", "opaque-upload.pdf", "Available Operations Guide"),)
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, scope={"document": filename},
        document_ids=[documents[0].id], document_reference={"kind": "named", "text": filename})
    plan = await _plan(query, payload, documents)
    assert plan.answer_contract.value == "CLARIFY" and plan.clarification_reason == "document_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ("Summarize this document", "สรุปเอกสารนี้"))
async def test_bare_deictic_summary_still_requires_disambiguation(query):
    documents = (_document("doc-1", "opaque-upload.pdf", "Harbor Operations Guide"),
                 _document("doc-2", "other-upload.pdf", "Orchard Operations Guide", run_id="run-2"))
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, scope={},
        document_ids=[documents[0].id], document_reference={"kind": "deictic", "text": None})
    plan = await _plan(query, payload, documents)
    assert plan.answer_contract.value == "CLARIFY"


@pytest.mark.asyncio
@pytest.mark.parametrize("title,query_title", (("Harbor Crane Inspection Guide", "harbor crane inspection guide"),
    ("คู่มือการให้น้ำสวนผลไม้", "คู่มือ การให้น้ำ สวนผลไม้")))
async def test_presentation_normalized_title_remains_a_proven_identity(title, query_title):
    documents = (_document("doc-1", "opaque-upload.pdf", title),
                 _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2"))
    query = f'Summarize "{query_title}"'
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=query, retrieval_query=query, scope={"document": title},
        document_ids=[documents[1].id], document_reference={"kind": "named", "text": title})
    plan = await _plan(query, payload, documents)
    assert plan.direct_answer is None and plan.resolved_documents == (documents[0],)


@pytest.mark.asyncio
@pytest.mark.parametrize("written,proposed", (("HR", "hr"), ("A.PDF", "a.pdf")))
@pytest.mark.parametrize("summary", (False, True))
@pytest.mark.parametrize("reference_kind", ("named", "topical"))
async def test_short_case_normalized_explicit_reference_does_not_broaden(written, proposed, summary, reference_kind):
    query = f'Summarize "{written}"' if summary else f'What is the interval in "{written}"?'
    documents = (_document("doc-1", "opaque-upload.pdf", "Harbor Operations Guide"),
                 _document("doc-2", "other-upload.pdf", "Orchard Operations Guide", run_id="run-2"))
    payload = _planner_payload(standalone_query=query, retrieval_query=query,
        scope={"document": proposed}, document_ids=[documents[0].id],
        document_reference={"kind": reference_kind, "text": proposed if reference_kind == "named" else None})
    if summary:
        payload.update(intent="document_overview", operation="summarize", answer_shape="summary")
    plan = await _plan(query, payload, documents)
    assert plan.answer_contract.value == "CLARIFY" and plan.clarification_reason == "document_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("title,question,topic", DOMAINS)
async def test_inferred_singular_metadata_name_does_not_list_the_full_inventory(title, question, topic):
    documents = (_document("doc-1", "opaque-upload.pdf", title),
                 _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2"))
    query = "Which document is attached?"
    payload = _planner_payload(intent="document_metadata", operation="show", answer_shape="scalar",
        cardinality="one", evidence_domains=["document_metadata"], standalone_query=query, retrieval_query="",
        scope={"document": title}, document_ids=[documents[0].id],
        document_reference={"kind": "named", "text": title})
    plan = await _plan(query, payload, documents)
    assert plan.answer_contract.value == "CLARIFY" and plan.clarification_reason == "multiple_documents"
    assert plan.answer_spec.operation == "show"
