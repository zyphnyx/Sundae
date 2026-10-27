from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.lean_retrieval import plan_lean_retrieval
from app.services.locator_navigation import StructuralNavigationStatus
from app.services.locator_resolver import (
    LocatorMention,
    LocatorPlan,
    LocatorResolution,
    LocatorResolutionStatus,
    StructuralAnchor,
)
from app.services.query_orchestrator import QueryPlan
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import StructuralReasonCode
from app.utils.query_intent import AnswerContract, QueryClassification, QueryIntent


def _make_plan(query: str, resolved_docs=()) -> QueryPlan:
    qc = QueryClassification(
        intent=QueryIntent.FACT_QA,
        confidence=0.95,
        reason="test",
        answer_contract=AnswerContract.DIRECT,
    )
    return QueryPlan(
        original_query=query,
        standalone_query=query,
        classification=qc,
        effective_classification=qc,
        resolved_documents=tuple(resolved_docs),
    )


def _make_anchor(
    document_id: str,
    parent_id: str,
    ordinal: str = "6.4",
    title: str = "การรักษาความดัน",
    ingestion_run_id: str = "run_a",
    detection_source: str = "toc_entry",
    anchor_id: str = "toc-anchor",
) -> StructuralAnchor:
    return StructuralAnchor(
        document_id=document_id,
        document_name=f"{document_id}.pdf",
        ingestion_run_id=ingestion_run_id,
        parent_id=parent_id,
        chunk_index=0,
        raw_heading=f"หัวข้อ {ordinal} {title} .... 57",
        kind="section",
        ordinal=ordinal,
        title=title,
        detection_source=detection_source,
        anchor_id=anchor_id,
    )


async def _run_retrieval(monkeypatch, plan, locator, retrieve_fn, navigation_fn):
    import app.services.lean_retrieval as lr
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(return_value=[])))
    plan_with_locator = replace(plan, locator_plan=locator)
    return await plan_lean_retrieval(
        plan=plan_with_locator,
        organization_id="org1",
        bot_id="bot1",
        supabase=None,
        context_budget_chars=8000,
        retrieval_top_k=10,
        rerank_top_k=5,
        transform_fn=None,
        retrieve_fn=retrieve_fn,
        embedding_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        locator_resolver_fn=AsyncMock(return_value=locator),
        navigation_fn=navigation_fn,
    )


@pytest.mark.asyncio
async def test_toc_to_body_retrieval_retains_matching_section_body(monkeypatch):
    """Two unrelated manuals: Manual A has TOC anchor for Section 6.4.

    Body candidates from Manual A containing Section 6.4 evidence must reach generation,
    while Manual B is excluded.
    """
    plan = _make_plan(
        "ตามหัวข้อ 6.4 แนวทางรักษาความดันโลหิต",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
            type("Doc", (), {"id": "doc_manual_b", "active_ingestion_run_id": "run_b", "ready": True})(),
        ],
    )

    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        title="การรักษาความดัน",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )

    # Hybrid candidates contains body chunk for 6.4 from Manual A, and a chunk from Manual B
    body_chunk_a = RetrievedParentChunk(
        id="chunk_body_6_4",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 6.4 การรักษาความดันโลหิตสูงในผู้ป่วยหลอดเลือดสมอง ให้ควบคุมระดับความดัน...",
        chunk_index=50,
        page_start=57,
        page_end=57,
    )
    chunk_b = RetrievedParentChunk(
        id="chunk_b_unrelated",
        document_id="doc_manual_b",
        document_name="Manual B",
        ingestion_run_id="run_b",
        text="Manual B Section 6.4 completely unrelated text...",
        chunk_index=10,
        page_start=15,
        page_end=15,
    )

    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ\n6.4 การรักษาความดันโลหิต..... หน้า 57",
            chunk_index=2,
            page_start=5,
            page_end=5,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()
    nav_body = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [body_chunk_a],
        "groups": [],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [body_chunk_a, chunk_b],
    })())
    mock_nav = AsyncMock(side_effect=[nav_toc, nav_body])

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    delivered_ids = {p.id for p in result.rag_result.parent_chunks}
    assert "chunk_body_6_4" in delivered_ids
    assert "chunk_b_unrelated" not in delivered_ids
    assert result.rag_result.retrieval_trace.get("toc_body_recovery") == "resolved"


@pytest.mark.asyncio
async def test_toc_to_body_excludes_neighboring_sections(monkeypatch):
    """A neighboring section (e.g. 6.3) in the same manual that does not contain evidence
    for Section 6.4 must be excluded.
    """
    plan = _make_plan(
        "ตามหัวข้อ 6.4 แนวทางรักษาความดัน",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )

    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        title="การรักษา",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )

    body_6_4 = RetrievedParentChunk(
        id="chunk_6_4",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 6.4 แนวทางการรักษาความดันโลหิต...",
        chunk_index=50,
        page_start=57,
        page_end=57,
    )
    neighbor_6_3 = RetrievedParentChunk(
        id="chunk_6_3",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 6.3 การประเมินความเสี่ยงโรคไตเรื้อรัง ไม่ได้กล่าวถึง 6.4...",
        chunk_index=45,
        page_start=52,
        page_end=53,
    )

    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ 6.4 ..... หน้า 57",
            chunk_index=2,
            page_start=5,
            page_end=5,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()
    nav_body = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [body_6_4],
        "groups": [],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [body_6_4, neighbor_6_3],
    })())
    mock_nav = AsyncMock(side_effect=[nav_toc, nav_body])

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    delivered_ids = {p.id for p in result.rag_result.parent_chunks}
    assert "chunk_6_4" in delivered_ids
    assert "chunk_6_3" not in delivered_ids


@pytest.mark.asyncio
async def test_toc_to_body_excludes_stale_ingestion(monkeypatch):
    """Candidates from an older or inactive ingestion run must be excluded."""
    plan = _make_plan(
        "ตามหัวข้อ 6.4 แนวทางรักษาความดัน",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_current", "ready": True})(),
        ],
    )

    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        title="6.4",
        ingestion_run_id="run_current",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )

    stale_body = RetrievedParentChunk(
        id="chunk_stale_6_4",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_stale_old",
        text="หัวข้อ 6.4 ข้อมูลเก่า...",
        chunk_index=50,
        page_start=57,
        page_end=57,
    )

    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_current",
            text="สารบัญ 6.4",
            chunk_index=2,
            page_start=5,
            page_end=5,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [stale_body],
    })())
    mock_nav = AsyncMock(return_value=nav_toc)

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    delivered_ids = {p.id for p in result.rag_result.parent_chunks}
    assert "chunk_stale_6_4" not in delivered_ids


@pytest.mark.asyncio
async def test_toc_to_body_duplicate_sections_across_docs_returns_unproven(monkeypatch):
    """Duplicate section numbers across documents without disambiguation must return ownership unproven."""
    plan = _make_plan(
        "ตามหัวข้อ 6.4 ข้อกำหนด",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
            type("Doc", (), {"id": "doc_manual_b", "active_ingestion_run_id": "run_b", "ready": True})(),
        ],
    )

    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    anchor_a = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    anchor_b = _make_anchor(
        document_id="doc_manual_b",
        parent_id="chunk_toc_b",
        ordinal="6.4",
        ingestion_run_id="run_b",
        detection_source="toc_entry",
        anchor_id="anchor_toc_b",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.AMBIGUOUS,
            candidates=[anchor_a, anchor_b],
        )],
    )

    chunk_a = RetrievedParentChunk(
        id="chunk_a_6_4",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 6.4 ใน Manual A",
        chunk_index=10,
        page_start=12,
        page_end=12,
    )
    chunk_b = RetrievedParentChunk(
        id="chunk_b_6_4",
        document_id="doc_manual_b",
        document_name="Manual B",
        ingestion_run_id="run_b",
        text="หัวข้อ 6.4 ใน Manual B",
        chunk_index=10,
        page_start=12,
        page_end=12,
    )

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [chunk_a, chunk_b],
    })())
    mock_nav = AsyncMock(return_value=type("NavResult", (), {
        "status": StructuralNavigationStatus.AMBIGUOUS,
        "reason_code": StructuralReasonCode.LOCATOR_AMBIGUOUS,
        "parent_chunks": [],
        "groups": [],
    })())

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    assert len(result.rag_result.parent_chunks) == 0
    assert result.rag_result.decision == "lean_locator_ownership_unproven"


@pytest.mark.asyncio
async def test_explicit_toc_request_delivers_toc_evidence_directly(monkeypatch):
    """When query explicitly requests TOC/สารบัญ, TOC chunks are delivered directly."""
    plan = _make_plan(
        "ขอสารบัญหัวข้อ 6.4",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )

    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        title="การรักษา",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )

    toc_chunk = RetrievedParentChunk(
        id="chunk_toc_a",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="สารบัญ\n6.4 การรักษาความดันโลหิต..... หน้า 57",
        chunk_index=2,
        page_start=5,
        page_end=5,
    )

    mock_retrieve = AsyncMock()
    mock_nav = AsyncMock(return_value=type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [toc_chunk],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })())

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    # For explicit TOC query, TOC chunk is delivered
    assert len(result.rag_result.parent_chunks) == 1
    assert result.rag_result.parent_chunks[0].id == "chunk_toc_a"


@pytest.mark.asyncio
async def test_section_3_20_rejected_when_querying_section_3_2(monkeypatch):
    """When querying Section 3.2, a candidate chunk representing Section 3.20 must NOT be
    accepted by canonical locator resolution, and must return lean_locator_boundary_unproven.
    """
    plan = _make_plan(
        "ตามหัวข้อ 3.2 ขั้นตอนการตรวจสอบ",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )
    mention = LocatorMention(raw_text="หัวข้อ 3.2", span=(3, 13), ordinal="3.2")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="3.2",
        title="ขั้นตอนการตรวจสอบ",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )
    # Candidate chunk has Section 3.20, not Section 3.2
    chunk_3_20 = RetrievedParentChunk(
        id="chunk_3_20",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 3.20 การปรับตั้งความเร็วรอบเครื่องยนต์\nเนื้อหารายละเอียดของ 3.20",
        chunk_index=60,
        page_start=70,
        page_end=70,
    )
    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ\n3.2 ขั้นตอนการตรวจสอบ..... หน้า 25",
            chunk_index=1,
            page_start=3,
            page_end=3,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [chunk_3_20],
    })())
    mock_nav = AsyncMock(return_value=nav_toc)

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    assert result.rag_result.decision == "lean_locator_boundary_unproven"
    assert result.rag_result.parent_chunks == []
    assert result.rag_result.retrieval_trace.get("toc_body_recovery") != "resolved"


@pytest.mark.asyncio
async def test_cross_reference_mention_rejected_when_querying_section_3_2(monkeypatch):
    """An unrelated section merely containing a cross-reference 'ดูหัวข้อ 3.2' in body text
    must NOT resolve section identity and must return lean_locator_boundary_unproven.
    """
    plan = _make_plan(
        "ตามหัวข้อ 3.2 ขั้นตอนการตรวจสอบ",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )
    mention = LocatorMention(raw_text="หัวข้อ 3.2", span=(3, 13), ordinal="3.2")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="3.2",
        title="ขั้นตอนการตรวจสอบ",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )
    # Chunk heading is Section 8.1, body mentions 3.2 as reference
    chunk_cross_ref = RetrievedParentChunk(
        id="chunk_8_1",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 8.1 การบำรุงรักษาทั่วไป\nสำหรับขั้นตอนความดัน โปรดดูหัวข้อ 3.2 สำหรับรายละเอียดเพิ่มเติม",
        chunk_index=80,
        page_start=90,
        page_end=90,
    )
    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ\n3.2 ขั้นตอนการตรวจสอบ..... หน้า 25",
            chunk_index=1,
            page_start=3,
            page_end=3,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [chunk_cross_ref],
    })())
    mock_nav = AsyncMock(return_value=nav_toc)

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    assert result.rag_result.decision == "lean_locator_boundary_unproven"
    assert result.rag_result.parent_chunks == []
    assert result.rag_result.retrieval_trace.get("toc_body_recovery") != "resolved"


@pytest.mark.asyncio
async def test_failed_boundary_navigation_returns_unproven_and_zero_chunks(monkeypatch):
    """When canonical resolution identifies the body section but boundary navigation fails
    (status != SUFFICIENT), zero unverified candidates must be delivered and recovery must not be resolved.
    """
    plan = _make_plan(
        "ตามหัวข้อ 6.4 แนวทางรักษาความดัน",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )
    mention = LocatorMention(raw_text="หัวข้อ 6.4", span=(3, 13), ordinal="6.4")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="6.4",
        title="การรักษา",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )
    body_chunk = RetrievedParentChunk(
        id="chunk_6_4",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="หัวข้อ 6.4 แนวทางการรักษาความดันโลหิต...\nเนื้อหาขั้นตอน...",
        chunk_index=50,
        page_start=57,
        page_end=57,
    )
    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ\n6.4 การรักษาความดันโลหิต..... หน้า 57",
            chunk_index=2,
            page_start=5,
            page_end=5,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()
    # Boundary navigation fails!
    nav_body_failed = type("NavResult", (), {
        "status": StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
        "reason_code": StructuralReasonCode.LOCATOR_NOT_FOUND,
        "parent_chunks": [],
        "groups": [],
    })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [body_chunk],
    })())
    mock_nav = AsyncMock(side_effect=[nav_toc, nav_body_failed])

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=mock_nav,
    )

    assert result.rag_result.decision == "lean_locator_boundary_unproven"
    assert result.rag_result.parent_chunks == []
    assert result.rag_result.retrieval_trace.get("toc_body_recovery") != "resolved"


@pytest.mark.asyncio
async def test_candidate_discovery_fetches_continuation_chunk_from_active_document(monkeypatch):
    """Candidate subset contains only partial section evidence (chunk 1).
    Candidate-derived scopes must be stripped so boundary navigation verifies
    boundaries against active document storage and returns continuation chunks
    (e.g. locking-pin instructions on page 2).
    """
    plan = _make_plan(
        "ตามข้อ 3.2 ขั้นตอนการตรวจสอบและล็อคสลัก",
        resolved_docs=[
            type("Doc", (), {"id": "doc_manual_a", "active_ingestion_run_id": "run_a", "ready": True})(),
        ],
    )
    mention = LocatorMention(raw_text="ข้อ 3.2", span=(4, 10), ordinal="3.2")
    toc_anchor = _make_anchor(
        document_id="doc_manual_a",
        parent_id="chunk_toc_a",
        ordinal="3.2",
        title="ขั้นตอนการตรวจสอบและล็อคสลัก",
        ingestion_run_id="run_a",
        detection_source="toc_entry",
        anchor_id="anchor_toc_a",
    )
    locator = LocatorPlan(
        mentions=[mention],
        resolutions=[LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            selected=[toc_anchor],
        )],
    )

    # Retrieval only discovered the first chunk (page 10)
    body_chunk_p1 = RetrievedParentChunk(
        id="chunk_body_3_2_p1",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="ข้อ 3.2 ขั้นตอนการตรวจสอบและล็อคสลัก\n1. ตรวจสอบสลักก่อนเริ่มการทำงาน...",
        chunk_index=15,
        page_start=10,
        page_end=10,
    )
    # Continuation chunk (page 11) located in active document storage
    body_chunk_p2 = RetrievedParentChunk(
        id="chunk_body_3_2_p2",
        document_id="doc_manual_a",
        document_name="Manual A",
        ingestion_run_id="run_a",
        text="2. การใส่สลักล็อค (Locking-Pin Insertion Procedure):\nดันสลักเข้าตำแหน่งให้สุดจนได้ยินเสียงคลิก...",
        chunk_index=16,
        page_start=11,
        page_end=11,
    )

    nav_toc = type("NavResult", (), {
        "status": StructuralNavigationStatus.SUFFICIENT,
        "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
        "parent_chunks": [RetrievedParentChunk(
            id="chunk_toc_a",
            document_id="doc_manual_a",
            document_name="Manual A",
            ingestion_run_id="run_a",
            text="สารบัญ\n3.2 ขั้นตอนการตรวจสอบและล็อคสลัก ..... หน้า 10",
            chunk_index=2,
            page_start=2,
            page_end=2,
        )],
        "groups": [type("Group", (), {"anchor": toc_anchor})()],
    })()

    passed_body_plans = []

    async def _mock_navigation(locator_plan, **kwargs):
        # First call is for TOC
        if not passed_body_plans:
            passed_body_plans.append(locator_plan)
            return nav_toc
        # Second call is for Body recovery
        passed_body_plans.append(locator_plan)
        # Verify that candidate-derived scopes were stripped
        for res in locator_plan.resolutions:
            assert res.selected_scopes == (), "Candidate-derived scopes must be stripped for navigation"
            assert res.candidate_scopes == (), "Candidate-derived scopes must be stripped for navigation"
        return type("NavResult", (), {
            "status": StructuralNavigationStatus.SUFFICIENT,
            "reason_code": StructuralReasonCode.STRUCTURE_FOUND,
            "parent_chunks": [body_chunk_p1, body_chunk_p2],
            "groups": [type("Group", (), {"anchor": res.selected[0]})() for res in locator_plan.resolutions if res.selected],
        })()

    mock_retrieve = AsyncMock(return_value=type("Cands", (), {
        "parent_chunks": [body_chunk_p1],
    })())

    result = await _run_retrieval(
        monkeypatch=monkeypatch,
        plan=plan,
        locator=locator,
        retrieve_fn=mock_retrieve,
        navigation_fn=_mock_navigation,
    )

    assert result.rag_result.decision == "lean_ranked_candidates"
    assert len(result.rag_result.parent_chunks) == 2
    assert result.rag_result.parent_chunks[0].id == "chunk_body_3_2_p1"
    assert result.rag_result.parent_chunks[1].id == "chunk_body_3_2_p2"
    assert "Locking-Pin" in result.rag_result.parent_chunks[1].text
    assert result.rag_result.retrieval_trace.get("toc_body_recovery") == "resolved"
