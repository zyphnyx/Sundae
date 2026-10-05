"""Document identity must not replace an overview's content request."""
from dataclasses import replace

import pytest

from app.services.query_orchestrator import build_semantic_query_plan
from tests.test_title_identity import _document, _overview


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Harbor Crane Inspection Protocol", "Orchard Nutrient Calibration Guide"])
@pytest.mark.parametrize("wrong_planner_document", [False, True])
async def test_source_title_only_draft_preserves_original_overview_request(title, wrong_planner_document):
    intended = _document("doc-a", "opaque-013.pdf", title)
    other = _document("doc-b", "opaque-027.pdf", "Other Operations Guide", run_id="run-2")
    question = f"Summarize the key findings in {title}"

    async def planner(**kwargs):
        return replace(_overview(document_ids=((other if wrong_planner_document else intended).id,),
            scope={"document": title}), subject=title, standalone_query=title, retrieval_query=title)

    result = await build_semantic_query_plan(question, organization_id="org-a", bot_id="bot-a",
        authorized_documents=(intended, other), semantic_plan_fn=planner)
    assert result.resolved_documents == (intended,)
    assert result.standalone_query == question
    assert result.retrieval_query == question
    assert "subject" not in result.answer_spec.scope
    assert result.answer_spec.scope["document"] == title


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Harbor Crane Inspection Protocol", "Orchard Nutrient Calibration Guide"])
async def test_actual_content_subject_is_retained(title):
    document = _document("doc-a", "opaque-013.pdf", title)

    async def planner(**kwargs):
        return replace(_overview(document_ids=(document.id,), scope={"document": title}),
            subject="inspection requirements", standalone_query=f"Summarize {title}",
            retrieval_query="inspection requirements")

    result = await build_semantic_query_plan(f"Summarize {title}", organization_id="org-a", bot_id="bot-a",
        authorized_documents=(document,), semantic_plan_fn=planner)
    assert result.answer_spec.scope["subject"] == "inspection requirements"
    assert result.retrieval_query == "inspection requirements"
