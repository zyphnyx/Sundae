"""A guessed inventory name must not override a declared topical summary."""
import pytest
from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import parse_semantic_decision
from tests.test_semantic_query_planner import _planner_payload
from tests.test_title_identity import _document

DOMAINS = [("Harbor Crane Operating Guide", "harbor continuity practices"),
           ("Orchard Irrigation Protocol", "orchard nutrient controls")]

async def plan_with_proposal(title, question, reference, *, scope_document=None):
    document = _document("doc-1", "opaque-upload.pdf", title)
    other = _document("doc-2", "other-upload.pdf", "Other Operations Guide", run_id="run-2")
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        standalone_query=question, retrieval_query=question, subject=title, scope={"document": scope_document or title},
        requested_fields=[{"key": "summary", "description": "key points", "required": True}],
        document_ids=[document.id], document_reference=reference)
    async def planner(**kwargs):
        return parse_semantic_decision(payload, user_query=question, authorized_documents=(document, other))
    return await build_semantic_query_plan(question, organization_id="synthetic-org", bot_id="synthetic-bot",
        authorized_documents=(document, other), semantic_plan_fn=planner)

@pytest.mark.asyncio
@pytest.mark.parametrize("title,topic", DOMAINS)
async def test_topical_summary_discards_unwritten_document_scope_but_keeps_query(title, topic):
    question = "Summarize " + topic + "."
    plan = await plan_with_proposal(title, question, {"kind": "topical", "text": None})
    assert plan.direct_answer is None and plan.clarification_reason is None
    assert plan.answer_spec.scope.get("document") is None and plan.answer_subject is None
    assert plan.standalone_query == question and plan.retrieval_query == question
    assert tuple(d.id for d in plan.resolved_documents) == ("doc-1", "doc-2")

@pytest.mark.asyncio
@pytest.mark.parametrize("title,topic", DOMAINS)
async def test_explicit_named_summary_keeps_the_same_proposed_document_scope(title, topic):
    plan = await plan_with_proposal(title, f'Summarize "{title}".', {"kind": "named", "text": title})
    assert plan.direct_answer is None
    assert plan.answer_spec.scope["document"] == title
    assert tuple(d.id for d in plan.resolved_documents) == ("doc-1",)

@pytest.mark.asyncio
@pytest.mark.parametrize("title,missing", [("Harbor Crane Operating Guide", "Harbor Emergency Handbook"),
    ("Orchard Irrigation Protocol", "Orchard Nutrient Handbook")])
async def test_a_user_written_unknown_document_scope_still_clarifies(title, missing):
    plan = await plan_with_proposal(title, f'Summarize "{missing}".', {"kind": "topical", "text": None},
        scope_document=missing)
    assert plan.answer_contract.value == "CLARIFY" and plan.clarification_reason == "document_not_found"
    assert plan.answer_spec.scope["document"] == missing
