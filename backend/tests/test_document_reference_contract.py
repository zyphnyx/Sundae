"""Unproven named document requests cannot broaden to topical retrieval."""
import pytest
from types import SimpleNamespace
from app.services.query_orchestrator import build_semantic_query_plan
from app.services.semantic_query_planner import parse_semantic_decision, SemanticPlannerError
from tests.test_semantic_query_planner import _planner_payload
from tests.test_title_identity import _document


DOMAINS = ["Harbor Emergency Guide", "Orchard Nutrient Protocol"]

async def make_plan(question, reference):
    document = _document("doc-1", "opaque-upload.pdf", "Available Operations Guide")
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        subject=None, standalone_query=question, retrieval_query=question,
        document_reference=reference)
    if reference is None:
        payload.pop("document_reference")
    async def planner(**kwargs):
        return parse_semantic_decision(payload, user_query=question, authorized_documents=(document,))
    return await build_semantic_query_plan(question, organization_id="org-a", bot_id="bot-a",
        authorized_documents=(document,), semantic_plan_fn=planner)


@pytest.mark.asyncio
@pytest.mark.parametrize("title", DOMAINS)
@pytest.mark.parametrize("declared", [False, True])
async def test_missing_scope_never_broadens_an_unproven_document_reference(title, declared):
    reference = {"kind": "named", "text": title} if declared else None
    plan = await make_plan(f'Summarize the document "{title}"', reference)
    assert plan.answer_contract.value == "CLARIFY"
    assert plan.clarification_reason in {"document_not_found", "document_reference_unproven"}
    assert plan.direct_answer is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("title", DOMAINS)
async def test_incidental_available_title_does_not_replace_the_requested_missing_document(title):
    plan = await make_plan(f'Summarize "{title}", not Available Operations Guide',
        {"kind": "named", "text": title})
    assert plan.answer_contract.value == "CLARIFY"
    assert plan.clarification_reason == "document_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("topic", ["harbor continuity practices", "orchard nutrient controls"])
async def test_declared_topical_summary_keeps_bounded_authorized_retrieval(topic):
    plan = await make_plan("Summarize " + topic, {"kind": "topical", "text": None})
    assert plan.direct_answer is None
    assert len(plan.resolved_documents) == 1 and plan.resolved_documents[0].id == "doc-1"


@pytest.mark.parametrize("title", DOMAINS)
def test_unwritten_model_name_is_an_inferred_content_request(title):
    payload = _planner_payload(document_ids=[], document_reference={"kind": "named", "text": title})
    decision = parse_semantic_decision(payload, user_query="Summarize continuity practices", authorized_documents=())
    assert decision.document_reference_kind == "none"
    assert decision.document_reference_text is None
    assert decision.document_ids == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("title", DOMAINS)
async def test_live_planner_missing_reference_contract_fails_once_without_extra_retries(monkeypatch, title):
    from app.services import semantic_query_planner as planner
    from tests.test_semantic_query_planner import _PlannerClient
    payload = _planner_payload(document_ids=[])
    payload.pop("document_reference")
    client = _PlannerClient([payload, payload])
    monkeypatch.setattr(planner.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(planner, "get_settings", lambda: SimpleNamespace(llm_model="synthetic",
        query_transform_model=None, ollama_base_url="http://synthetic.invalid", query_transform_timeout_seconds=1,
        ollama_num_ctx=8192))
    with pytest.raises(SemanticPlannerError, match="missing_document_reference"):
        await planner.plan_semantic_query(user_query=f"Summarize {title}", previous_query=None, authorized_documents=())
    assert len(client.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("title", DOMAINS)
async def test_literal_named_reference_selects_exact_source_title_with_missing_scope(title):
    intended = _document("doc-1", "opaque-upload.pdf", title)
    incidental = _document("doc-2", "opaque-other.pdf", "Other Operations Guide", run_id="run-2")
    question = f'Summarize "{title}", not Other Operations Guide'
    payload = _planner_payload(intent="document_overview", operation="summarize", answer_shape="summary",
        subject=None, standalone_query=question, retrieval_query=question, document_ids=["doc-2"],
        document_reference={"kind": "named", "text": title})
    async def planner(**kwargs):
        return parse_semantic_decision(payload, user_query=question, authorized_documents=(intended, incidental))
    plan = await build_semantic_query_plan(question, organization_id="org-a", bot_id="bot-a",
        authorized_documents=(intended, incidental), semantic_plan_fn=planner)
    assert plan.direct_answer is None and plan.resolved_documents == (intended,)
    assert plan.answer_spec.scope["document"] == title
