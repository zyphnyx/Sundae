from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.services.locator_navigation import (
    StructuralNavigationStatus,
    apply_context_budget,
    merge_structural_evidence,
    navigate_locator_plan,
)
from app.services.locator_resolver import resolve_locator_plan_against_parents
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import ActiveParentPage, RetrievedParentChunk
from app.utils.document_structure import (
    LocatorResolutionStatus,
    StructuralReasonCode,
    build_locator_plan,
)


def _parent(
    parent_id: str,
    text: str,
    *,
    chunk_index: int,
    page: int | None = None,
    document_id: str = "doc-1",
    run_id: str = "run-active",
    score: float = 0.0,
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        document_id=document_id,
        document_name="policy.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=page if page is not None else chunk_index + 1,
        page_end=page if page is not None else chunk_index + 1,
        best_child_similarity=score,
        ingestion_run_id=run_id,
    )


def _resolved(query: str, parents: list[RetrievedParentChunk]):
    return resolve_locator_plan_against_parents(build_locator_plan(query), parents)


def _page_fetcher(parents: list[RetrievedParentChunk]) -> AsyncMock:
    ordered = sorted(parents, key=lambda parent: parent.chunk_index)

    async def fetch_page(*, anchor, start_chunk_index, limit, **_kwargs):
        assert anchor.ingestion_run_id == "run-active"
        available = [
            parent for parent in ordered if parent.chunk_index >= start_chunk_index
        ]
        return ActiveParentPage(
            parents=tuple(available[:limit]),
            reached_document_end=len(available) <= limit,
        )

    return AsyncMock(side_effect=fetch_page)


@pytest.mark.asyncio
async def test_exact_container_retrieves_bounded_structural_span() -> None:
    parents = [
        _parent("section-2", "หมวดที่ 2 การออกหุ้น", chunk_index=10),
        _parent("article-4", "ข้อ 4 หุ้นของบริษัท", chunk_index=11),
        _parent("article-5", "ข้อ 5 การออกใบหุ้น", chunk_index=12),
        _parent("section-3", "หมวดที่ 3 คณะกรรมการ", chunk_index=13),
    ]
    fetch_page = _page_fetcher(parents)

    result = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        window_size=2,
        max_parents=8,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.id for parent in result.parent_chunks] == [
        "section-2",
        "article-4",
        "article-5",
    ]
    assert result.groups[0].boundary_proven is True
    assert result.groups[0].boundary_reason == "peer_or_higher_heading"
    assert result.groups[0].contiguous is True
    assert "structural_anchor" in result.parent_chunks[0].evidence_provenance
    assert "structural_expansion" in result.parent_chunks[1].evidence_provenance


@pytest.mark.asyncio
async def test_leaf_locator_retrieves_only_containing_parent() -> None:
    parents = [
        _parent("article-6", "ข้อ 6 จำกัดการถือหุ้น", chunk_index=20),
        _parent("article-7", "ข้อ 7 การโอนหุ้น", chunk_index=21),
    ]
    result = await navigate_locator_plan(
        _resolved("ข้อ 6 จำกัดคนต่างด้าวเท่าไร", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.id for parent in result.parent_chunks] == ["article-6"]
    assert result.groups[0].boundary_reason == "peer_or_higher_heading"


@pytest.mark.asyncio
async def test_leaf_locator_includes_continuation_until_next_article() -> None:
    parents = [
        _parent("article-6", "ข้อ 6 จำกัดการถือหุ้น", chunk_index=20),
        _parent("article-6b", "ข้อความต่อเนื่องของข้อเดียวกัน", chunk_index=21),
        _parent("article-7", "ข้อ 7 การโอนหุ้น", chunk_index=22),
    ]
    result = await navigate_locator_plan(
        _resolved("ข้อ 6 จำกัดคนต่างด้าวเท่าไร", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.id for parent in result.parent_chunks] == [
        "article-6",
        "article-6b",
    ]
    assert result.groups[0].boundary_reason == "peer_or_higher_heading"


@pytest.mark.asyncio
async def test_comparison_requires_and_retrieves_both_locator_groups() -> None:
    parents = [
        _parent("article-6", "ข้อ 6 จำกัดการถือหุ้น", chunk_index=20),
        _parent("article-7", "ข้อ 7 การโอนหุ้น", chunk_index=21),
    ]
    result = await navigate_locator_plan(
        _resolved("เปรียบเทียบข้อ 6 กับข้อ 7", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert len(result.groups) == 2
    assert all(group.sufficient for group in result.groups)
    assert {parent.id for parent in result.parent_chunks} == {
        "article-6",
        "article-7",
    }


@pytest.mark.asyncio
async def test_ambiguous_ordinal_never_navigates_or_guesses() -> None:
    parents = [
        _parent("article-2", "ข้อ 2 นิยาม", chunk_index=2),
        _parent("section-2", "หมวดที่ 2 การออกหุ้น", chunk_index=10),
    ]
    plan = _resolved("สรุปข้อกำหนดที่ 2", parents)
    fetch_page = AsyncMock()

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert plan.status is LocatorResolutionStatus.AMBIGUOUS
    assert result.status is StructuralNavigationStatus.AMBIGUOUS
    assert result.parent_chunks == ()
    fetch_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_nonexistent_locator_never_fabricates_evidence() -> None:
    parents = [_parent("section-2", "หมวดที่ 2 การออกหุ้น", chunk_index=10)]
    fetch_page = AsyncMock()

    result = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 99", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.NOT_FOUND
    assert result.parent_chunks == ()
    fetch_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_canonical_navigation_does_not_refetch_stale_ingestion_run() -> None:
    anchor_parent = _parent("section-2", "หมวดที่ 2", chunk_index=10)
    wrong_run_parent = _parent(
        "section-2",
        "หมวดที่ 2 stale",
        chunk_index=10,
        run_id="run-old",
    )
    fetch_page = AsyncMock(
        return_value=ActiveParentPage(
            parents=(wrong_run_parent,),
            reached_document_end=True,
        )
    )

    result = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", [anchor_parent]),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.ingestion_run_id for parent in result.parent_chunks] == [
        "run-active"
    ]
    fetch_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_structural_and_semantic_evidence_deduplicate_by_parent_run() -> None:
    parents = [
        _parent("section-2", "หมวดที่ 2", chunk_index=10, score=0.8),
        _parent("article-4", "ข้อ 4", chunk_index=11),
        _parent("section-3", "หมวดที่ 3", chunk_index=12),
    ]
    navigation = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )
    semantic = RerankedResult(
        parent_chunks=[parents[0]],
        surviving_texts=[parents[0].text],
        decision="reranked",
        retrieval_count=10,
        evidence_count=4,
    )

    merged = merge_structural_evidence(
        semantic,
        navigation,
        context_budget_chars=10_000,
    )

    assert [parent.id for parent in merged.parent_chunks] == [
        "section-2",
        "article-4",
    ]
    assert "both" in merged.parent_chunks[0].evidence_provenance
    assert merged.parent_chunks[0].structurally_required is True


@pytest.mark.asyncio
async def test_structural_required_parent_survives_semantic_reranker_omission() -> None:
    parents = [
        _parent("section-2", "หมวดที่ 2", chunk_index=10),
        _parent("article-4", "ข้อ 4", chunk_index=11),
        _parent("section-3", "หมวดที่ 3", chunk_index=12),
    ]
    navigation = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )
    unrelated = _parent("semantic-only", "ข้อมูลอื่น", chunk_index=2, score=0.99)
    semantic = RerankedResult(
        parent_chunks=[unrelated],
        surviving_texts=[unrelated.text],
        decision="reranked",
    )

    merged = merge_structural_evidence(
        semantic,
        navigation,
        context_budget_chars=10_000,
    )

    assert {parent.id for parent in merged.parent_chunks} >= {
        "section-2",
        "article-4",
    }
    assert set(merged.required_evidence_group_ids) == {
        navigation.groups[0].group_id
    }


@pytest.mark.asyncio
async def test_context_budget_never_returns_partial_structural_span() -> None:
    parents = [
        _parent("section-2", "หมวดที่ 2 " + "ก" * 80, chunk_index=10),
        _parent("article-4", "ข้อ 4 " + "ข" * 80, chunk_index=11),
        _parent("section-3", "หมวดที่ 3", chunk_index=12),
    ]

    result = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=100,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert result.reason_code is StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS
    assert result.generation_strategy == "multi_pass"
    assert [parent.id for parent in result.parent_chunks] == [
        "section-2",
        "article-4",
    ]
    assert result.groups[0].parent_chunks


def test_ordinary_semantic_evidence_is_unchanged_when_within_budget() -> None:
    parents = [
        _parent("fact-1", "ทุนจดทะเบียน 16 ล้านบาท", chunk_index=1),
        _parent("fact-2", "ชำระแล้วเต็มจำนวน", chunk_index=2),
    ]
    result = RerankedResult(
        parent_chunks=parents,
        surviving_texts=[parent.text for parent in parents],
        decision="reranked",
    )

    budgeted = apply_context_budget(result, context_budget_chars=10_000)

    assert budgeted.parent_chunks == parents
    assert budgeted.surviving_texts == [parent.text for parent in parents]
    assert budgeted.context_budget_status == "within_budget"


@pytest.mark.asyncio
async def test_structural_citations_keep_actual_parent_and_page_identity() -> None:
    parents = [
        _parent("section-2", "หมวดที่ 2", chunk_index=10, page=4),
        _parent("article-4", "ข้อ 4", chunk_index=11, page=5),
        _parent("section-3", "หมวดที่ 3", chunk_index=12, page=6),
    ]
    navigation = await navigate_locator_plan(
        _resolved("สรุปหมวดที่ 2", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )
    merged = merge_structural_evidence(
        RerankedResult(parent_chunks=[], surviving_texts=[]),
        navigation,
        context_budget_chars=10_000,
    )

    assert [
        (parent.id, parent.document_id, parent.page_start, parent.page_end)
        for parent in merged.parent_chunks
    ] == [
        ("section-2", "doc-1", 4, 4),
        ("article-4", "doc-1", 5, 5),
    ]
