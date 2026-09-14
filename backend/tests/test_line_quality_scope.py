"""Synthetic development regressions, not a replay of historical retrieval."""
import pytest

from app.services.query_orchestrator import build_query_plan
from app.services.rag_pipeline import _scope_named_document_coverage
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import extract_named_document_subject
from app.utils.query_intent import QueryIntent


@pytest.mark.parametrize("title", ["HR", "IT", "คู่มือความปลอดภัย"])
@pytest.mark.parametrize("demonstrative", ["นี้", "ดังกล่าว"])
def test_demonstrative_is_not_part_of_named_document_identity(title, demonstrative):
    query = f"เอกสาร {title} {demonstrative}กล่าวถึงเรื่องใดบ้าง"
    subject = extract_named_document_subject(query)
    assert subject == title
    parent = RetrievedParentChunk(id="p", document_id="d", document_name=f"{title}.pdf",
                                  text="# Equipment\nEquipment must be inspected.")
    assert _scope_named_document_coverage([parent], subject) == [parent]


@pytest.mark.parametrize("query", ["แล้ววันพักร้อนเริ่มต้นล่ะ", "What about annual leave?",
                                    "แล้วค่าจัดส่งล่ะ", "What about delivery fees?"])
def test_explicit_topic_does_not_inherit_previous_question(query):
    plan = build_query_plan(query, previous_query="What time does the office open?")
    assert plan.standalone_query == query
    assert not plan.history_used


@pytest.mark.asyncio
async def test_named_overview_reaches_linked_document_coverage(monkeypatch):
    from unittest.mock import AsyncMock
    from app.services import rag_pipeline
    parent = RetrievedParentChunk(id="p", document_id="d", document_name="IT.pdf",
        text="# Equipment\nEquipment must be inspected before use.\n# Support\nContact the service desk for repairs.")
    fetch = AsyncMock(return_value=[parent])
    monkeypatch.setattr(rag_pipeline, "fetch_document_overview_chunks", fetch)
    query = "เอกสาร IT นี้กล่าวถึงเรื่องใดบ้าง"
    plan = build_query_plan(query)
    result = await rag_pipeline.retrieve_and_rerank(query_text=query,
        query_embedding=[], organization_id="org", bot_id="bot",
        query_intent=plan.effective_intent)
    fetch.assert_awaited_once_with(organization_id="org", bot_id="bot")
    assert result.parent_chunks
    assert {p.document_id for p in result.parent_chunks} == {"d"}


@pytest.mark.parametrize("query", [
    "What topics does this document cover?",
    "Which major topics does the file cover?",
    "Which topics are covered in this document?",
])
def test_document_topic_inventory_is_outline(query):
    assert build_query_plan(query).effective_intent is QueryIntent.DOCUMENT_OUTLINE


@pytest.mark.parametrize("query", [
    "What topics does astronomy cover?", "What is the document storage fee?",
])
def test_subject_specific_question_is_not_document_outline(query):
    assert build_query_plan(query).effective_intent is QueryIntent.FACT_QA
