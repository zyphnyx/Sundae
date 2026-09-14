from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.services.locator_navigation import (
    StructuralNavigationStatus,
    apply_context_budget,
    merge_structural_evidence,
    navigate_locator_plan,
)
from app.services.locator_resolver import (
    resolve_locator_plan_against_parents,
    resolve_locator_plan_with_kind_relaxation_against_parents,
)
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


def _relaxed(query: str, parents: list[RetrievedParentChunk]):
    return resolve_locator_plan_with_kind_relaxation_against_parents(
        build_locator_plan(query), parents,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("following", [
    "Refunds are issued within 14 days.\n6. Termination",
    "5. Refund Policy\nRefunds are issued within 14 days.",
    "5. Refund Policy continued\nRefunds are issued within 14 days.",
])
async def test_recovery_peek_cannot_discard_continuation(following):
    anchor = _parent("heading", "5. Refund Policy", chunk_index=30)
    parents = [anchor, _parent("body", following, chunk_index=31)]
    result = await navigate_locator_plan(
        _relaxed("Quote Section 5 in full", [anchor]),
        organization_id="org-1", bot_id="bot-1", context_budget_chars=10000,
        fetch_page_fn=_page_fetcher(parents),
    )
    assert result.status is StructuralNavigationStatus.BOUNDARY_NOT_FOUND
    assert not result.parent_chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True])
async def test_recovery_empty_peek_requires_explicit_document_end(confirmed):
    anchor = _parent("heading", "5. Refund Policy\nRefunds take 14 days.", chunk_index=30)
    async def fetch_page(*, start_chunk_index, **kwargs):
        return ActiveParentPage(
            parents=(anchor,) if start_chunk_index == 30 else (),
            reached_document_end=False if start_chunk_index == 30 else confirmed,
        )
    result = await navigate_locator_plan(
        _relaxed("Quote Section 5 in full", [anchor]),
        organization_id="org-1", bot_id="bot-1", context_budget_chars=10000,
        fetch_page_fn=fetch_page,
    )
    assert result.status is (StructuralNavigationStatus.SUFFICIENT if confirmed
                             else StructuralNavigationStatus.BOUNDARY_NOT_FOUND)


# F06 reachability: the earliest boundary where production could accept an
# unproven, potentially heading-only structural unit as SUFFICIENT.
#
# `plan_and_retrieve` fails closed for almost every structural-navigation
# outcome (see query_orchestrator.py). The one exception is the semantic
# kind-relaxation recovery branch, used when an explicit-kind mention (e.g.
# "Section 5") is not found by exact kind+ordinal, is retried with kind
# relaxed, and matches a differently-classified anchor (e.g. a bare
# numbered heading such as "5. Refund Policy", classified kind="ordinal").
# `resolve_locator_plan_with_kind_relaxation_against_parents` deliberately
# clears `selected_scopes` for that recovered resolution (see its own
# comment: candidate parents "only prove the anchor identity"), forcing
# `navigate_locator_plan` through `_navigate_one` instead of the
# document-structure-index `_group_from_scope` path used by ordinary
# chapter/section/article locators.
#
# `_navigate_one` only performs peer-boundary search when
# `anchor.kind in {"chapter", "section", "article"}`. For every other kind
# (including "ordinal" and "named") it has no reliable hierarchy level to
# bound against, so it collects exactly one parent-chunk window and (as of
# the fix below) now proves that window is actually complete before
# accepting it: either nothing contiguous follows, or the next contiguous
# content visibly starts an unrelated heading of any kind. If neither is
# provable -- e.g. ingestion split the heading into its own chunk, separate
# from plain-prose body text with no heading marker of its own -- navigation
# now fails closed (BOUNDARY_NOT_FOUND) instead of silently reporting
# SUFFICIENT with only the heading. This reproduces the F06 symptom through
# real production code (not a synthetic raw-parent harness) and verifies
# the fix.


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_accepts_complete_single_chunk_quotation() -> None:
    """Positive control: heading and full body share one contiguous chunk."""

    parents = [
        _parent(
            "policy-5",
            "5. Refund Policy\n"
            "Refunds are issued within 14 days of the return request.",
            chunk_index=30,
        ),
    ]
    plan = _relaxed("Please quote me Section 5 in full.", parents)
    assert plan.status is LocatorResolutionStatus.RESOLVED
    assert plan.resolutions[0].mention.kind == "section"

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.id for parent in result.parent_chunks] == ["policy-5"]
    assert "14 days" in result.parent_chunks[0].text
    assert result.parent_chunks[0].structural_slice_id
    assert result.parent_chunks[0].source_start_offset == 0
    assert result.parent_chunks[0].source_end_offset == len(parents[0].text)


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_slices_before_adjacent_heading() -> None:
    """A proven parent can contain the next peer heading after the answer."""

    source = (
        "5. Refund Policy\n"
        "Refunds are issued within 14 days of the return request.\n"
        "6. Termination\n"
        "Either party may terminate with notice."
    )
    parent = _parent("policy-5", source, chunk_index=30)
    result = await navigate_locator_plan(
        _relaxed("Please quote me Section 5 in full.", [parent]),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher([parent]),
    )

    expected = (
        "5. Refund Policy\n"
        "Refunds are issued within 14 days of the return request.\n"
    )
    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert len(result.parent_chunks) == 1
    recovered = result.parent_chunks[0]
    assert recovered.text == expected.rstrip()
    assert recovered.source_start_offset == 0
    assert recovered.source_end_offset == len(expected.rstrip())
    assert source[recovered.source_start_offset:recovered.source_end_offset] == recovered.text
    assert "locator_kind_relaxed" in recovered.evidence_provenance
    assert "Termination" not in recovered.text


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_fails_closed_on_split_heading() -> None:
    """Negative control (truncated): body lives in the very next contiguous
    chunk, with no heading marker of its own and no intervening peer
    heading. Fixed behavior: navigation cannot prove the single window is
    complete, so it fails closed instead of accepting a heading-only unit
    as SUFFICIENT (the reachable F06 gap this fix closes)."""

    parents = [
        _parent("policy-5-heading", "5. Refund Policy", chunk_index=30),
        _parent(
            "policy-5-body",
            "Refunds are issued within 14 days of the return request.",
            chunk_index=31,
        ),
    ]
    plan = _relaxed("Please quote me Section 5 in full.", parents)

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.BOUNDARY_NOT_FOUND
    assert result.parent_chunks == ()
    assert result.groups[0].boundary_proven is False
    assert result.groups[0].sufficient is False


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_accepts_short_entry_before_unrelated_heading() -> None:
    """Confirms the fix is not overly conservative: when the next contiguous
    chunk visibly starts a different heading (of any kind), the single short
    entry genuinely is complete and should still resolve as SUFFICIENT."""

    parents = [
        _parent("policy-5-heading", "5. Refund Policy", chunk_index=30),
        _parent(
            "termination-6",
            "6. Termination\nThis agreement may be terminated with 30 days notice.",
            chunk_index=31,
        ),
    ]
    plan = _relaxed("Please quote me Section 5 in full.", parents)

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.SUFFICIENT
    assert [parent.id for parent in result.parent_chunks] == ["policy-5-heading"]
    assert result.groups[0].boundary_proven is True
    assert result.groups[0].boundary_reason == "unrelated_heading_follows"


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_rejects_a_gapped_boundary_peek() -> None:
    """A later heading cannot prove the missing adjacent chunk is harmless."""

    parents = [
        _parent("policy-5-heading", "5. Refund Policy", chunk_index=30),
        _parent("termination-6", "6. Termination", chunk_index=32),
    ]
    result = await navigate_locator_plan(
        _relaxed("Please quote me Section 5 in full.", parents),
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=_page_fetcher(parents),
    )

    assert result.status is StructuralNavigationStatus.NON_CONTIGUOUS
    assert result.parent_chunks == ()


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_propagates_peek_active_run_failure() -> None:
    """A failed boundary proof must preserve the active-run failure reason."""

    parent = _parent("policy-5-heading", "5. Refund Policy", chunk_index=30)
    plan = _relaxed("Please quote me Section 5 in full.", [parent])

    async def fetch_page(*, start_chunk_index, **_kwargs):
        if start_chunk_index == 30:
            return ActiveParentPage(parents=(parent,), reached_document_end=False)
        return ActiveParentPage(status="active_run_mismatch")

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.ACTIVE_RUN_MISMATCH
    assert result.parent_chunks == ()


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_never_fabricates_absent_ordinal() -> None:
    """Control: genuinely absent ordinal still fails closed, no fabrication."""

    parents = [_parent("unrelated", "9. Warranty Terms", chunk_index=5)]
    plan = _relaxed("Please quote me Section 5 in full.", parents)
    fetch_page = AsyncMock()

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.NOT_FOUND
    assert result.parent_chunks == ()
    fetch_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_kind_relaxed_recovery_stays_ambiguous_for_duplicate_ordinal() -> None:
    """Control (wrong-section risk): relaxation matches ordinal across kinds,
    so two differently-classified headings sharing ordinal 5 must stay
    AMBIGUOUS rather than an arbitrary pick. (Note: two anchors of the *same*
    kind and ordinal are a distinct, separately-worth-flagging behavior --
    they collapse into one "continuation" anchor by ordinal alone, without
    comparing titles; that is not exercised by this control.)"""

    parents = [
        _parent("policy-5", "5. Refund Policy", chunk_index=30),
        _parent("chapter-5", "Chapter 5 Miscellaneous", chunk_index=80),
    ]
    plan = _relaxed("Please quote me Section 5 in full.", parents)
    fetch_page = AsyncMock()

    result = await navigate_locator_plan(
        plan,
        organization_id="org-1",
        bot_id="bot-1",
        context_budget_chars=10_000,
        fetch_page_fn=fetch_page,
    )

    assert result.status is StructuralNavigationStatus.AMBIGUOUS
    assert result.parent_chunks == ()
    fetch_page.assert_not_awaited()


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
