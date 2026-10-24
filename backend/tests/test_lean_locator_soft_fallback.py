"""Synthetic regressions for LOCATOR_OVERFILTERING_EMPTY_FALLBACK.

Failure class: LOCATOR_OVERFILTERING_EMPTY_FALLBACK
When a query contains a locator mention (such as a section/article number),
but structural locator ownership or navigation fails to establish an active boundary,
the retrieval engine should gracefully fall back to evaluating candidate parent chunks
using standard semantic/document ownership rather than discarding all hybrid candidates.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.title_identity import SourceTitleIdentity
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import LocatorResolution, LocatorResolutionStatus, StructuralAnchor


def _make_plan_and_locator(query: str, doc_id: str, doc_name: str, doc_title: str):
    doc = AuthorizedDocument(
        id=doc_id,
        name=doc_name,
        status="ready",
        active_ingestion_run_id="run-1",
        title_identities=(
            SourceTitleIdentity(doc_title, "first_page_heading", 1, ingestion_run_id="run-1"),
        ),
    )
    plan = build_query_plan(query)
    plan = replace(
        plan,
        resolved_documents=(doc,),
        answer_spec=AnswerSpecification(AnswerShape.SCALAR),
    )
    return plan


@pytest.mark.asyncio
async def test_locator_soft_fallback_recovers_hybrid_candidates_english(monkeypatch):
    """Synthetic Example 1: Section locator navigation fails boundary, but hybrid search has owned chunks."""
    query = "Under Delta Research Manual, what does Section 4.2 require for equipment calibration?"
    plan = _make_plan_and_locator(query, "doc-delta", "delta_manual.pdf", "Delta Research Manual")

    # Anchor exists in index, but navigation reports BOUNDARY_NOT_FOUND
    anchor = StructuralAnchor(
        document_id="doc-delta",
        document_name="delta_manual.pdf",
        ingestion_run_id="run-1",
        parent_id="p-1",
        chunk_index=3,
        raw_heading="Section 4.2",
        kind="article",
        ordinal="4",
        anchor_id="anchor-delta-42",
    )
    locator = plan.locator_plan.with_resolutions((
        LocatorResolution(
            plan.locator_plan.mentions[0],
            LocatorResolutionStatus.AMBIGUOUS,
            candidates=(anchor,),
        ),
    ))

    owned_chunk = RetrievedParentChunk(
        id="p-delta-content",
        document_id="doc-delta",
        document_name="delta_manual.pdf",
        ingestion_run_id="run-1",
        chunk_index=3,
        page_start=4,
        text="Delta Research Manual\nSection 4.2 Equipment Calibration\nCalibration must be performed bi-weekly by certified engineers.",
    )

    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[owned_chunk]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_active_parent_page",
        AsyncMock(side_effect=RuntimeError("Boundary fetch offline")),
    )
    navigation = AsyncMock(return_value=StructuralNavigationResult(StructuralNavigationStatus.BOUNDARY_NOT_FOUND))

    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="test-org",
        bot_id="test-bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1] * 128)),
    )

    # Must NOT fail closed with empty parent chunks; soft fallback engages
    assert len(result.rag_result.parent_chunks) > 0
    assert result.rag_result.parent_chunks[0].id == "p-delta-content"
    assert result.rag_result.retrieval_trace.get("locator_fallback") == "semantic_candidates"


@pytest.mark.asyncio
async def test_locator_soft_fallback_recovers_hybrid_candidates_thai(monkeypatch):
    """Synthetic Example 2: Thai clause locator navigation unproven, but hybrid search has owned chunks."""
    query = "ตามระเบียบศูนย์วิจัยธารา ข้อ ๑๒ กำหนดขั้นตอนการจัดเก็บตัวอย่างน้ำอย่างไร"
    plan = _make_plan_and_locator(query, "doc-thara", "thara_rule.pdf", "ระเบียบศูนย์วิจัยธารา")

    # Anchor exists, but ownership narrowing is unproven (e.g. title spacing mismatch)
    anchor = StructuralAnchor(
        document_id="doc-thara",
        document_name="thara_rule.pdf",
        ingestion_run_id="run-1",
        parent_id="p-thara-anchor",
        chunk_index=2,
        raw_heading="ข้อ ๑๒",
        kind="article",
        ordinal="12",
        anchor_id="anchor-thara-12",
    )
    locator = plan.locator_plan.with_resolutions((
        LocatorResolution(
            plan.locator_plan.mentions[0],
            LocatorResolutionStatus.AMBIGUOUS,
            candidates=(anchor,),
        ),
    ))

    owned_chunk = RetrievedParentChunk(
        id="p-thara-content",
        document_id="doc-thara",
        document_name="thara_rule.pdf",
        ingestion_run_id="run-1",
        chunk_index=2,
        page_start=3,
        text="ระเบียบศูนย์วิจัยธารา\nข้อ ๑๒ การจัดเก็บตัวอย่างน้ำต้องดำเนินการในขวดแก้วปลอดเชื้อและแช่เย็นทันที",
    )

    monkeypatch.setattr(
        "app.services.lean_retrieval.search_parent_chunks_hybrid",
        AsyncMock(return_value=[owned_chunk]),
    )
    monkeypatch.setattr(
        "app.services.lean_retrieval.fetch_active_parent_page",
        AsyncMock(side_effect=RuntimeError("Boundary fetch offline")),
    )
    navigation = AsyncMock(return_value=StructuralNavigationResult(StructuralNavigationStatus.NOT_FOUND))

    result = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="test-org",
        bot_id="test-bot",
        answer_path="lean",
        locator_resolver_fn=AsyncMock(return_value=locator),
        locator_navigation_fn=navigation,
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1] * 128)),
    )

    # Must deliver the owned chunk via semantic locator fallback
    assert len(result.rag_result.parent_chunks) > 0
    assert result.rag_result.parent_chunks[0].id == "p-thara-content"
    assert result.rag_result.retrieval_trace.get("locator_fallback") == "semantic_candidates"
