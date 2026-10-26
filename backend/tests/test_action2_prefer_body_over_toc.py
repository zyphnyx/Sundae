"""Synthetic characterization tests for Action 2: Prefer body content over TOC entries.

Failure class: navigational text occupies evidence slots needed for substantive content.
"""

from __future__ import annotations

import pytest
from app.utils.document_structure import (
    DocumentStructureIndex,
    StructuralAnchor,
    build_document_structure_index,
    extract_locator_mentions,
    build_locator_plan,
)
from app.services.locator_resolver import resolve_locator_plan_against_indexes
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent


def test_prefer_body_heading_over_toc_entry_when_both_present():
    """Astra synthetic check: An equipment manual contains the same heading in its TOC and body.

    Substantive query must prefer the body anchor over the TOC anchor.
    """
    plan = build_locator_plan("According to Section 2 (Calibration), how do I calibrate the sensor?")
    
    # Anchor in TOC chunk (page 2)
    anchor_toc = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-toc",
        chunk_index=0,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="toc_entry",
        anchor_id="a-toc",
        scope_id="s-toc",
    )
    # Anchor in Body chunk (page 12)
    anchor_body = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-body",
        chunk_index=5,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="text_heading",
        anchor_id="a-body",
        scope_id="s-body",
    )
    idx = DocumentStructureIndex(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        document_name="equipment_manual.pdf",
        anchors=(anchor_toc, anchor_body),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx,))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    assert res.status.value == "resolved"
    assert len(res.selected) == 1
    # Must select the body anchor, NOT the TOC anchor
    assert res.selected[0].chunk_index == 5
    assert res.selected[0].anchor_id == "a-body"


def test_preserve_toc_entry_when_user_explicitly_requests_toc_or_navigation():
    """Astra synthetic check: TOC entries must be preserved for navigation and explicit TOC questions."""
    plan = build_locator_plan("What page is Section 2 (Calibration) on in the table of contents?")
    anchor_toc = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-toc",
        chunk_index=0,
        raw_heading="2. Calibration ................. 12",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="toc_entry",
        anchor_id="a-toc",
        scope_id="s-toc",
    )
    anchor_body = StructuralAnchor(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        parent_id="p-body",
        chunk_index=5,
        raw_heading="2. Calibration",
        kind="ordinal",
        ordinal="2",
        title="Calibration",
        document_name="equipment_manual.pdf",
        detection_source="text_heading",
        anchor_id="a-body",
        scope_id="s-body",
    )
    idx = DocumentStructureIndex(
        document_id="doc-manual",
        ingestion_run_id="run-1",
        document_name="equipment_manual.pdf",
        anchors=(anchor_toc, anchor_body),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx,))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    # For a TOC query, TOC candidate is preserved
    selected_ids = {a.anchor_id for a in res.selected or res.candidates}
    assert "a-toc" in selected_ids


def test_price_table_ending_in_numbers_remains_retrievable_and_unfiltered():
    """Astra synthetic check: A price table contains many lines ending in numbers and must remain retrievable."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk
    
    table_text = (
        "| Service Package | Standard Fee (THB) |\n"
        "|---|---|\n"
        "| Basic Inspection | 500 |\n"
        "| Standard Tune-up | 1200 |\n"
        "| Full Overhaul | 3500 |\n"
        "| Emergency Diagnostics | 1800 |\n"
    )
    parent_table = RetrievedParentChunk(
        id="p-table",
        document_id="doc-price",
        chunk_index=3,
        text=table_text,
    )
    # Price table must NOT be classified as a navigational TOC chunk!
    assert _is_navigational_toc_chunk(parent_table.text) is False


def test_toc_chunk_detected_by_structural_signals():
    """Verify that a pure table of contents chunk is identified as navigational."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk

    toc_text = (
        "สารบัญ\n\n"
        "1. บทนำ ................................................. 1\n"
        "2. การวัดความดันโลหิต ..................................... 5\n"
        "3. การประเมินผู้ป่วย ....................................... 12\n"
        "4. การรักษาด้วยยา ......................................... 25\n"
        "5. ภาวะแทรกซ้อน .......................................... 40\n"
        "6.4 การรักษาในผู้ป่วยโรคหลอดเลือดสมอง ....................... 57\n"
    )
    assert _is_navigational_toc_chunk(toc_text) is True


def test_substantive_chunk_with_toc_mention_is_not_falsely_suppressed():
    """A body chunk that merely mentions 'สารบัญ' in running text must not be suppressed."""
    from app.services.lean_retrieval import _is_navigational_toc_chunk

    body_text = (
        "ตามที่ได้ระบุไว้ในสารบัญเบื้องต้น นโยบายฉบับนี้มีผลบังคับใช้กับพนักงานทุกคน "
        "โดยครอบคลุมการปฏิบัติงานในเวลาทำการปกติ และการทำงานล่วงเวลาตามที่ได้รับอนุมัติจากผู้บังคับบัญชา "
        "พนักงานจะต้องบันทึกเวลาเข้าและออกงานทุกครั้งผ่านระบบอิเล็กทรอนิกส์ของบริษัท"
    )
    assert _is_navigational_toc_chunk(body_text) is False


def test_entity_verification_rejects_conjunction_hallucinations():
    """Astra review P1: Conjunction handling must not accept fabricated names crossing unrelated words."""
    from app.services.lean_verification import is_entity_supported_by_quotes

    assert is_entity_supported_by_quotes("Cedar Research Institute", ["Cedar and Maple Institute"]) is False
    assert is_entity_supported_by_quotes("Alice Smith", ["Alice and Bob visited Charlie Smith"]) is False


def test_price_list_plain_text_not_classified_as_toc():
    """Astra review P2: Ordinary plain-text price/fee lists must not be classified as TOC."""
    from app.utils.document_structure import is_navigational_toc_chunk

    price_list = (
        "Service fees (USD)\n"
        "1. Inspection  500\n"
        "2. Tuning  1200\n"
        "3. Overhaul  3500\n"
    )
    assert is_navigational_toc_chunk(price_list) is False


def test_body_preference_intra_document_preserves_cross_document_ambiguity():
    """Astra review P1: Body preference within a document must not discard candidate anchors in other documents."""
    plan = build_locator_plan("In Pump Guide, what does Section 7.2 say?")
    anchor_pump_toc = StructuralAnchor(
        document_id="doc-pump",
        ingestion_run_id="run-1",
        parent_id="p-pump-toc",
        chunk_index=0,
        raw_heading="7.2 Calibration",
        kind="ordinal",
        ordinal="7.2",
        title="Calibration",
        document_name="Pump Guide.pdf",
        detection_source="toc_entry",
        anchor_id="a-pump-toc",
        scope_id="s-pump-toc",
    )
    anchor_filter_body = StructuralAnchor(
        document_id="doc-filter",
        ingestion_run_id="run-1",
        parent_id="p-filter-body",
        chunk_index=5,
        raw_heading="7.2 Calibration",
        kind="ordinal",
        ordinal="7.2",
        title="Calibration",
        document_name="Filter Guide.pdf",
        detection_source="text_heading",
        anchor_id="a-filter-body",
        scope_id="s-filter-body",
    )
    idx_pump = DocumentStructureIndex(
        document_id="doc-pump",
        ingestion_run_id="run-1",
        document_name="Pump Guide.pdf",
        anchors=(anchor_pump_toc,),
        scopes=(),
    )
    idx_filter = DocumentStructureIndex(
        document_id="doc-filter",
        ingestion_run_id="run-1",
        document_name="Filter Guide.pdf",
        anchors=(anchor_filter_body,),
        scopes=(),
    )
    resolved = resolve_locator_plan_against_indexes(plan, (idx_pump, idx_filter))
    assert len(resolved.resolutions) == 1
    res = resolved.resolutions[0]
    # Cross-document ambiguity must be preserved so document ownership checks can resolve Pump Guide!
    assert res.status.value == "ambiguous"
    candidate_doc_ids = {a.document_id for a in res.candidates}
    assert "doc-pump" in candidate_doc_ids
    assert "doc-filter" in candidate_doc_ids


def test_reranker_body_preference_not_displaced_by_higher_scoring_toc():
    """Astra review P2: When reranker scores TOC higher than body, body chunk must still be preferred when top_k=1."""
    from app.services.lean_retrieval import _select_with_required_slot_coverage
    from app.services.vector_search import RetrievedParentChunk

    toc_chunk = RetrievedParentChunk(
        id="p-toc",
        document_id="doc-manual",
        chunk_index=0,
        text="สารบัญ\n1. Overview ... 1\n2. Calibration ... 10\n",
        reranker_score=0.95,
    )
    body_chunk = RetrievedParentChunk(
        id="p-body",
        document_id="doc-manual",
        chunk_index=5,
        text="Section 2. Calibration\nTo calibrate the sensor, turn the screw clockwise until the LED turns green.",
        reranker_score=0.85,
    )
    ranked = [toc_chunk, body_chunk]
    parents = [body_chunk, toc_chunk]

    selected = _select_with_required_slot_coverage(
        parents=parents,
        ranked=ranked,
        required_slots=(),
        limit=1,
        is_toc_query=False,
    )
    assert len(selected) == 1
    assert selected[0].id == "p-body"


@pytest.mark.asyncio
async def test_toc_recovery_does_not_crash_unbound_local_error():
    """Astra review P1: When initial navigation is ambiguous and hybrid recovery runs, is_toc_query must be defined."""
    from unittest.mock import AsyncMock, patch, MagicMock
    from dataclasses import dataclass
    from app.services.lean_retrieval import plan_lean_retrieval
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from app.utils.query_intent import QueryIntent

    @dataclass
    class MockPlan:
        standalone_query: str = "How to calibrate the pressure valve?"
        retrieval_query: str = "How to calibrate the pressure valve?"
        fallback_transformed_query: str = "pressure valve calibration"
        effective_intent: Any = QueryIntent.FACT_QA
        is_lean_eligible: bool = True
        locator_plan: Any = None
        evidence_slot_plan: Any = None
        resolved_documents: tuple = ()
        classification: Any = None
        answer_spec: Any = None

    locator = build_locator_plan("Section 3.1")
    plan = MockPlan(
        locator_plan=locator,
        evidence_slot_plan=MagicMock(required_slots=()),
        classification=MagicMock(intent=QueryIntent.FACT_QA),
    )

    mock_locator_resolver = AsyncMock()
    mock_locator_resolver.return_value = locator

    mock_nav = AsyncMock()
    mock_nav.side_effect = [
        StructuralNavigationResult(status=StructuralNavigationStatus.AMBIGUOUS),
        StructuralNavigationResult(
            status=StructuralNavigationStatus.SUFFICIENT,
            parent_chunks=(
                RetrievedParentChunk(
                    id="p-recovery-body",
                    document_id="doc-1",
                    chunk_index=3,
                    text="3.1 Calibration instructions for pressure valve.",
                ),
            ),
        ),
    ]

    async def mock_retrieve(**kwargs):
        res = MagicMock()
        res.parent_chunks = [RetrievedParentChunk(id="p-hybrid", document_id="doc-1", chunk_index=1, text="hybrid text")]
        return res

    mock_embed = MagicMock()
    mock_embed.embed_query = AsyncMock(return_value=[0.1] * 10)

    with patch("app.services.lean_retrieval._narrow_locator_by_ownership", AsyncMock(return_value=locator)):
        res = await plan_lean_retrieval(
            plan=plan,
            organization_id="org-1",
            bot_id="bot-1",
            supabase=None,
            context_budget_chars=4000,
            retrieval_top_k=5,
            rerank_top_k=3,
            transform_fn=None,
            embedding_factory=lambda: mock_embed,
            retrieve_fn=mock_retrieve,
            locator_resolver_fn=mock_locator_resolver,
            navigation_fn=mock_nav,
        )
        assert res is not None
        assert res.rag_result.decision in ("lean_hybrid_locator_recovery", "lean_complete")


def test_ordinary_maintenance_instructions_not_classified_as_toc():
    """Five ordinary numbered steps without TOC header or page numbers must NOT be classified as TOC."""
    from app.utils.document_structure import is_navigational_toc_chunk

    instruction_text = (
        "1. Disconnect power supply.\n"
        "2. Release system pressure.\n"
        "3. Remove front access cover.\n"
        "4. Replace worn filter element.\n"
        "5. Refit cover and restore power."
    )
    assert is_navigational_toc_chunk(instruction_text) is False


def test_truncated_reranker_preserves_body_over_toc():
    """Astra synthetic check (P2): When reranker returns only a TOC entry,

    body evidence in the candidate pool is still preferred over TOC when not is_toc_query.
    """
    from app.services.lean_retrieval import _select_with_required_slot_coverage

    body_parent = RetrievedParentChunk(
        id="p-body-1",
        document_id="doc-1",
        chunk_index=5,
        text="Section 4.1 Calibration Procedure\nAdjust screw B until LED glows green.",
    )
    toc_parent = RetrievedParentChunk(
        id="p-toc-1",
        document_id="doc-1",
        chunk_index=1,
        text="TABLE OF CONTENTS\nSection 4.1 Calibration ................... page 15",
    )

    # 1. Non-TOC query: body selected despite ranked having only [toc_parent]
    selected = _select_with_required_slot_coverage(
        parents=[body_parent, toc_parent],
        ranked=[toc_parent],
        required_slots=(),
        limit=1,
        is_toc_query=False,
    )
    assert len(selected) == 1
    assert selected[0].id == "p-body-1"
    assert "Calibration Procedure" in selected[0].text

    # 2. Explicit TOC query: TOC candidate preserved
    selected_toc = _select_with_required_slot_coverage(
        parents=[body_parent, toc_parent],
        ranked=[toc_parent],
        required_slots=(),
        limit=1,
        is_toc_query=True,
    )
    assert len(selected_toc) == 1
    assert selected_toc[0].id == "p-toc-1"


@pytest.mark.asyncio
async def test_plan_lean_retrieval_reranks_full_candidate_pool():
    """Astra synthetic check (P2): Reranking receives the entire candidate pool (max(1, len(parents)))

    so all candidates are scored before applying body preference and final truncation.
    """
    from app.services.lean_retrieval import plan_lean_retrieval
    from app.services.ai_models import RerankResult
    from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
    from dataclasses import dataclass
    from unittest.mock import MagicMock, AsyncMock, patch

    p1 = RetrievedParentChunk(id="p1", document_id="doc1", chunk_index=1, text="Text 1")
    p2 = RetrievedParentChunk(id="p2", document_id="doc1", chunk_index=2, text="Text 2")
    p3 = RetrievedParentChunk(id="p3", document_id="doc1", chunk_index=3, text="Text 3")

    @dataclass
    class MockPlan:
        standalone_query: str = "What is Section 1?"
        retrieval_query: str = "What is Section 1?"
        fallback_transformed_query: str = "Section 1"
        effective_intent: Any = QueryIntent.FACT_QA
        is_lean_eligible: bool = True
        locator_plan: Any = None
        evidence_slot_plan: Any = None
        resolved_documents: tuple = ()
        classification: Any = None
        answer_spec: Any = None

    locator = build_locator_plan("")
    plan = MockPlan(
        locator_plan=locator,
        evidence_slot_plan=MagicMock(required_slots=()),
        classification=MagicMock(intent=QueryIntent.FACT_QA),
        standalone_query="What is Section 1?",
    )

    mock_reranker = MagicMock()
    mock_reranker.rerank = AsyncMock(return_value=[
        RerankResult(text="Text 1", score=0.9, original_index=0),
        RerankResult(text="Text 2", score=0.8, original_index=1),
        RerankResult(text="Text 3", score=0.7, original_index=2),
    ])

    async def mock_retrieve(**kwargs):
        res = MagicMock()
        res.parent_chunks = [p1, p2, p3]
        return res

    mock_embed = MagicMock()
    mock_embed.embed_query = AsyncMock(return_value=[0.1] * 10)

    with patch("app.services.lean_retrieval.get_reranker_service", return_value=mock_reranker), \
         patch("app.services.lean_retrieval._narrow_locator_by_ownership", AsyncMock(return_value=locator)):
        await plan_lean_retrieval(
            plan=plan,
            organization_id="org-1",
            bot_id="bot-1",
            supabase=None,
            context_budget_chars=4000,
            retrieval_top_k=5,
            rerank_top_k=1,  # Note rerank_top_k is 1!
            transform_fn=None,
            embedding_factory=lambda: mock_embed,
            retrieve_fn=mock_retrieve,
            locator_resolver_fn=AsyncMock(return_value=locator),
            navigation_fn=AsyncMock(return_value=StructuralNavigationResult(status=StructuralNavigationStatus.AMBIGUOUS)),
        )
        # Reranker must have been called with top_k >= len(parents) (3), NOT 1!
        mock_reranker.rerank.assert_awaited_once()
        call_kwargs = mock_reranker.rerank.await_args.kwargs
        assert call_kwargs["top_k"] >= 3


