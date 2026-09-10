"""
Unit tests for the Vector Search Service.

Uses mocked Supabase client to test the retrieval pipeline logic
without requiring a live database connection.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, call

from app.services.vector_search import (
    search_child_chunks,
    search_child_chunks_hybrid,
    fetch_active_parent_page,
    fetch_document_overview_chunks,
    fetch_parent_chunks,
    search_parent_chunks,
    search_parent_chunks_hybrid,
    MatchedChildChunk,
    RetrievedParentChunk,
)


# ── Fixtures ─────────────────────────────────────────────────────

FAKE_ORG_ID = "org-001-test"
FAKE_EMBEDDING = [0.1] * 1024  # 1024-dim dummy vector


def _make_child_row(
    child_id: str,
    parent_id: str,
    doc_id: str = "doc-001",
    chunk_index: int = 0,
    similarity: float = 0.95,
) -> dict:
    """Create a fake child chunk row as returned by the RPC function."""
    return {
        "id": child_id,
        "parent_id": parent_id,
        "document_id": doc_id,
        "chunk_index": chunk_index,
        "text": f"Child text for {child_id}",
        "similarity": similarity,
    }


def _make_hybrid_child_row(
    child_id: str,
    parent_id: str,
    doc_id: str = "doc-001",
    chunk_index: int = 0,
    vector_similarity: float = 0.4,
    lexical_score: float = 0.9,
    hybrid_score: float = 0.575,
    retrieval_source: str = "hybrid",
) -> dict:
    """Create a fake child chunk row as returned by the hybrid RPC."""
    return {
        "id": child_id,
        "parent_id": parent_id,
        "document_id": doc_id,
        "document_name": "policy.pdf",
        "chunk_index": chunk_index,
        "text": f"Hybrid child text for {child_id}",
        "page_start": 1,
        "page_end": 2,
        "similarity": hybrid_score,
        "vector_similarity": vector_similarity,
        "lexical_score": lexical_score,
        "hybrid_score": hybrid_score,
        "retrieval_source": retrieval_source,
        "ingestion_run_id": "run-active",
    }


def _make_parent_row(
    parent_id: str,
    doc_id: str = "doc-001",
    chunk_index: int = 0,
) -> dict:
    """Create a fake parent chunk row."""
    return {
        "id": parent_id,
        "document_id": doc_id,
        "chunk_index": chunk_index,
        "text": f"Full parent context for {parent_id}",
        "ingestion_run_id": "run-active",
    }


def _mock_supabase_rpc(response_data: list) -> MagicMock:
    """Create a mock Supabase client whose .rpc().execute() returns data.

    The Supabase async client pattern is:
        query = client.rpc("name", params)   # sync — returns query builder
        response = await query.execute()     # async — executes the query
    """
    mock_client = MagicMock()

    mock_response = MagicMock()
    mock_response.data = response_data

    # .rpc() returns a query builder (sync MagicMock)
    # .execute() on that builder is async
    mock_query_builder = MagicMock()
    mock_query_builder.execute = AsyncMock(return_value=mock_response)

    mock_client.rpc.return_value = mock_query_builder

    return mock_client


def _mock_supabase_table(response_data: list) -> MagicMock:
    """Create a mock Supabase client whose .table().select()...execute() works.

    Chain: client.table("x").select("...").in_("id", [...]).eq("org", "...").execute()
    All sync except .execute() which is async.
    """
    mock_client = MagicMock()

    mock_response = MagicMock()
    mock_response.data = response_data

    # Build the chain bottom-up: .eq() → has .execute()
    mock_eq = MagicMock()
    mock_eq.execute = AsyncMock(return_value=mock_response)

    mock_in = MagicMock()
    mock_in.eq.return_value = mock_eq

    mock_select = MagicMock()
    mock_select.in_.return_value = mock_in

    mock_table = MagicMock()
    mock_table.select.return_value = mock_select

    mock_client.table.return_value = mock_table

    return mock_client


def _mock_supabase_full(child_rows: list, parent_rows: list) -> MagicMock:
    """Create a mock that handles BOTH rpc() and table() calls."""
    mock_client = MagicMock()

    # ── RPC mock (for search_child_chunks) ───────────────────────
    rpc_response = MagicMock()
    rpc_response.data = child_rows

    rpc_builder = MagicMock()
    rpc_builder.execute = AsyncMock(return_value=rpc_response)
    mock_client.rpc.return_value = rpc_builder

    # ── Table mocks (parents plus exact active-run child hydration) ──
    def table_builder(rows: list) -> MagicMock:
        response = MagicMock()
        response.data = rows
        query = MagicMock()
        query.select.return_value = query
        query.in_.return_value = query
        query.eq.return_value = query
        query.order.return_value = query
        query.execute = AsyncMock(return_value=response)
        return query

    parent_table = table_builder(parent_rows)
    source_child_rows = [
        {
            **row,
            "ingestion_run_id": row.get("ingestion_run_id") or "run-active",
        }
        for row in child_rows
    ]
    child_table = table_builder(source_child_rows)
    mock_client.table.side_effect = lambda name: (
        child_table if name == "document_child_chunks" else parent_table
    )

    return mock_client


# ═══════════════════════════════════════════════════════════════════
# Tests for search_child_chunks
# ═══════════════════════════════════════════════════════════════════


class TestSearchChildChunks:
    """Tests for the vector similarity search on child chunks."""

    @pytest.mark.asyncio
    async def test_rpc_called_with_correct_params(self):
        """Verify that the RPC is called with embedding, org_id, and top_k."""
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            top_k=10,
            supabase=mock_client,
        )

        mock_client.rpc.assert_called_once_with(
            "match_child_chunks",
            {
                "query_embedding": FAKE_EMBEDDING,
                "target_org_id": FAKE_ORG_ID,
                "match_count": 10,
                "target_bot_id": None,
            },
        )

    @pytest.mark.asyncio
    async def test_bot_scoped_dense_call_always_sends_bot_scope(self):
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            bot_id="bot-001",
            top_k=10,
            supabase=mock_client,
        )

        rpc_name, rpc_params = mock_client.rpc.call_args.args
        assert rpc_name == "match_child_chunks"
        assert rpc_params["target_org_id"] == FAKE_ORG_ID
        assert rpc_params["target_bot_id"] == "bot-001"

    @pytest.mark.asyncio
    async def test_org_wide_dense_payload_keeps_explicit_null(self):
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            bot_id=None,
            supabase=mock_client,
        )

        rpc_params = mock_client.rpc.call_args.args[1]
        assert "target_bot_id" in rpc_params
        assert rpc_params["target_bot_id"] is None

    @pytest.mark.asyncio
    async def test_returns_matched_children(self):
        """Verify that RPC response rows are parsed into MatchedChildChunk."""
        rows = [
            _make_child_row("c1", "p1", similarity=0.95),
            _make_child_row("c2", "p1", similarity=0.88),
            _make_child_row("c3", "p2", similarity=0.72),
        ]
        mock_client = _mock_supabase_rpc(rows)

        results = await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert len(results) == 3
        assert all(isinstance(r, MatchedChildChunk) for r in results)
        assert results[0].id == "c1"
        assert results[0].similarity == 0.95

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """Verify graceful handling of zero matches."""
        mock_client = _mock_supabase_rpc([])

        results = await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert results == []

    @pytest.mark.asyncio
    async def test_org_id_is_always_passed(self):
        """Verify organization_id is ALWAYS sent to the RPC — security check."""
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        call_args = mock_client.rpc.call_args
        rpc_params = call_args[0][1]  # Second positional arg
        assert "target_org_id" in rpc_params
        assert rpc_params["target_org_id"] == FAKE_ORG_ID


class TestSearchChildChunksHybrid:
    """Tests for hybrid child chunk search."""

    @pytest.mark.asyncio
    async def test_hybrid_rpc_called_with_correct_params(self):
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks_hybrid(
            query_embedding=FAKE_EMBEDDING,
            query_text="deploy Friday",
            organization_id=FAKE_ORG_ID,
            bot_id="bot-001",
            top_k=15,
            supabase=mock_client,
        )

        mock_client.rpc.assert_called_once_with(
            "match_child_chunks_hybrid",
            {
                "query_embedding": FAKE_EMBEDDING,
                "query_text": "deploy Friday",
                "target_org_id": FAKE_ORG_ID,
                "match_count": 15,
                "target_bot_id": "bot-001",
            },
        )

    @pytest.mark.asyncio
    async def test_hybrid_rows_preserve_scores_and_source(self):
        rows = [_make_hybrid_child_row("c1", "p1", retrieval_source="lexical")]
        mock_client = _mock_supabase_rpc(rows)

        results = await search_child_chunks_hybrid(
            query_embedding=FAKE_EMBEDDING,
            query_text="policy code",
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert len(results) == 1
        assert results[0].similarity == pytest.approx(0.575)
        assert results[0].vector_similarity == pytest.approx(0.4)
        assert results[0].lexical_score == pytest.approx(0.9)
        assert results[0].hybrid_score == pytest.approx(0.575)
        assert results[0].retrieval_source == "lexical"
        assert results[0].document_name == "policy.pdf"


# ═══════════════════════════════════════════════════════════════════
# Tests for fetch_parent_chunks
# ═══════════════════════════════════════════════════════════════════


class TestFetchParentChunks:
    """Tests for fetching parent chunk records."""

    @pytest.mark.asyncio
    async def test_fetches_with_org_filter(self):
        """Verify that the table query filters by both parent_ids AND org_id."""
        parent_rows = [_make_parent_row("p1"), _make_parent_row("p2")]
        mock_client = _mock_supabase_table(parent_rows)

        await fetch_parent_chunks(
            parent_ids=["p1", "p2"],
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        # Verify the chained calls
        mock_client.table.assert_called_once_with("document_parent_chunks")
        table_mock = mock_client.table.return_value
        table_mock.select.assert_called_once_with(
            "id, document_id, ingestion_run_id, chunk_index, text, "
            "page_start, page_end"
        )
        select_mock = table_mock.select.return_value
        select_mock.in_.assert_called_once_with("id", ["p1", "p2"])
        in_mock = select_mock.in_.return_value
        in_mock.eq.assert_called_once_with("organization_id", FAKE_ORG_ID)

    @pytest.mark.asyncio
    async def test_returns_dict_keyed_by_id(self):
        """Verify result is a dict mapping parent_id → row."""
        parent_rows = [_make_parent_row("p1"), _make_parent_row("p2")]
        mock_client = _mock_supabase_table(parent_rows)

        result = await fetch_parent_chunks(
            parent_ids=["p1", "p2"],
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert "p1" in result
        assert "p2" in result
        assert result["p1"]["text"] == "Full parent context for p1"

    @pytest.mark.asyncio
    async def test_empty_parent_ids(self):
        """Empty parent_ids should return empty dict without calling DB."""
        mock_client = MagicMock()

        result = await fetch_parent_chunks(
            parent_ids=[],
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert result == {}
        mock_client.table.assert_not_called()


class TestFetchDocumentOverviewChunks:
    @pytest.mark.asyncio
    async def test_filters_linked_ready_documents_and_parent_org(self):
        documents_response = MagicMock(
            data=[
                {
                    "id": "doc-001",
                    "name": "curriculum.pdf",
                    "active_ingestion_run_id": "run-active",
                }
            ]
        )
        parents_response = MagicMock(
            data=[
                {
                    "id": "parent-1",
                    "document_id": "doc-001",
                    "ingestion_run_id": "run-active",
                    "chunk_index": 0,
                    "text": "Document title",
                    "page_start": 1,
                    "page_end": 1,
                }
            ]
        )

        documents_query = MagicMock()
        documents_query.select.return_value = documents_query
        documents_query.eq.return_value = documents_query
        documents_query.contains.return_value = documents_query
        documents_query.execute = AsyncMock(return_value=documents_response)

        parents_query = MagicMock()
        parents_query.select.return_value = parents_query
        parents_query.eq.return_value = parents_query
        parents_query.order.return_value = parents_query
        parents_query.range.return_value = parents_query
        parents_query.execute = AsyncMock(return_value=parents_response)

        mock_client = MagicMock()
        mock_client.table.side_effect = lambda name: (
            documents_query if name == "documents" else parents_query
        )

        result = await fetch_document_overview_chunks(
            organization_id=FAKE_ORG_ID,
            bot_id="bot-1",
            supabase=mock_client,
        )

        assert result[0].document_name == "curriculum.pdf"
        assert result[0].page_start == 1
        assert result[0].retrieval_source == "document_coverage"
        documents_query.contains.assert_called_once_with("bot_ids", ["bot-1"])
        assert documents_query.eq.call_args_list[0].args == (
            "organization_id",
            FAKE_ORG_ID,
        )
        assert parents_query.eq.call_args_list == [
            call("organization_id", FAKE_ORG_ID),
            call("document_id", "doc-001"),
            call("ingestion_run_id", "run-active"),
        ]

    @pytest.mark.asyncio
    async def test_paginates_before_page_coverage_selection(self):
        documents_response = MagicMock(
            data=[
                {
                    "id": "doc-001",
                    "name": "long-curriculum.pdf",
                    "active_ingestion_run_id": "run-active",
                }
            ]
        )
        parent_rows = [
            {
                "id": f"parent-{index}",
                "document_id": "doc-001",
                "ingestion_run_id": "run-active",
                "chunk_index": index,
                "text": f"Section {index}",
                "page_start": index + 1,
                "page_end": index + 1,
            }
            for index in range(501)
        ]

        documents_query = MagicMock()
        documents_query.select.return_value = documents_query
        documents_query.eq.return_value = documents_query
        documents_query.contains.return_value = documents_query
        documents_query.execute = AsyncMock(return_value=documents_response)

        parents_query = MagicMock()
        parents_query.select.return_value = parents_query
        parents_query.eq.return_value = parents_query
        parents_query.order.return_value = parents_query
        parents_query.range.return_value = parents_query
        parents_query.execute = AsyncMock(
            side_effect=[
                MagicMock(data=parent_rows[:500]),
                MagicMock(data=parent_rows[500:]),
            ]
        )

        mock_client = MagicMock()
        mock_client.table.side_effect = lambda name: (
            documents_query if name == "documents" else parents_query
        )

        result = await fetch_document_overview_chunks(
            organization_id=FAKE_ORG_ID,
            bot_id="bot-1",
            supabase=mock_client,
        )

        assert len(result) == 501
        assert result[-1].page_start == 501
        assert [call.args for call in parents_query.range.call_args_list] == [
            (0, 499),
            (500, 999),
        ]


class TestFetchActiveParentPage:
    @pytest.mark.asyncio
    async def test_scopes_page_to_eligible_document_and_exact_active_run(self):
        documents_query = MagicMock()
        documents_query.select.return_value = documents_query
        documents_query.eq.return_value = documents_query
        documents_query.contains.return_value = documents_query
        documents_query.limit.return_value = documents_query
        documents_query.execute = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": "doc-001",
                        "name": "policy.pdf",
                        "active_ingestion_run_id": "run-active",
                    }
                ]
            )
        )

        parents_query = MagicMock()
        parents_query.select.return_value = parents_query
        parents_query.eq.return_value = parents_query
        parents_query.gte.return_value = parents_query
        parents_query.order.return_value = parents_query
        parents_query.range.return_value = parents_query
        parents_query.execute = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": f"parent-{index}",
                        "document_id": "doc-001",
                        "ingestion_run_id": "run-active",
                        "chunk_index": index,
                        "text": f"parent {index}",
                        "page_start": index,
                        "page_end": index,
                    }
                    for index in (4, 5, 6)
                ]
            )
        )
        client = MagicMock()
        client.table.side_effect = lambda table: (
            documents_query if table == "documents" else parents_query
        )

        result = await fetch_active_parent_page(
            document_id="doc-001",
            ingestion_run_id="run-active",
            organization_id=FAKE_ORG_ID,
            bot_id="bot-1",
            start_chunk_index=4,
            limit=2,
            supabase=client,
        )

        assert [parent.id for parent in result.parents] == [
            "parent-4",
            "parent-5",
        ]
        assert result.reached_document_end is False
        assert all(
            parent.ingestion_run_id == "run-active" for parent in result.parents
        )
        documents_query.contains.assert_called_once_with("bot_ids", ["bot-1"])
        assert parents_query.eq.call_args_list == [
            call("organization_id", FAKE_ORG_ID),
            call("document_id", "doc-001"),
            call("ingestion_run_id", "run-active"),
        ]
        parents_query.gte.assert_called_once_with("chunk_index", 4)
        parents_query.range.assert_called_once_with(0, 2)

    @pytest.mark.asyncio
    async def test_rejects_stale_requested_run_before_parent_query(self):
        documents_query = MagicMock()
        documents_query.select.return_value = documents_query
        documents_query.eq.return_value = documents_query
        documents_query.contains.return_value = documents_query
        documents_query.limit.return_value = documents_query
        documents_query.execute = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": "doc-001",
                        "name": "policy.pdf",
                        "active_ingestion_run_id": "run-active",
                    }
                ]
            )
        )
        client = MagicMock()
        client.table.return_value = documents_query

        result = await fetch_active_parent_page(
            document_id="doc-001",
            ingestion_run_id="run-stale",
            organization_id=FAKE_ORG_ID,
            bot_id="bot-1",
            start_chunk_index=0,
            limit=4,
            supabase=client,
        )

        assert result.status == "active_run_mismatch"
        assert result.parents == ()
        client.table.assert_called_once_with("documents")


# ═══════════════════════════════════════════════════════════════════
# Tests for search_parent_chunks (full pipeline)
# ═══════════════════════════════════════════════════════════════════


class TestSearchParentChunks:
    """Tests for the full Parent-Child retrieval pipeline."""

    @pytest.mark.asyncio
    async def test_full_pipeline(self):
        """End-to-end test: child search → parent mapping → aggregation."""
        child_rows = [
            _make_child_row("c1", "p1", similarity=0.95),
            _make_child_row("c2", "p1", similarity=0.88),
            _make_child_row("c3", "p2", similarity=0.72),
        ]
        parent_rows = [_make_parent_row("p1"), _make_parent_row("p2")]

        mock_client = _mock_supabase_full(child_rows, parent_rows)

        results = await search_parent_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        # Should return 2 parents (p1 and p2)
        assert len(results) == 2
        assert all(isinstance(r, RetrievedParentChunk) for r in results)

        # Results should be sorted by best_child_similarity descending
        assert results[0].best_child_similarity >= results[1].best_child_similarity

        # p1 should have 2 children (c1 + c2), p2 should have 1 child (c3)
        p1 = next(r for r in results if r.id == "p1")
        p2 = next(r for r in results if r.id == "p2")
        assert len(p1.matched_children) == 2
        assert len(p2.matched_children) == 1
        assert p1.best_child_similarity == 0.95
        assert p2.best_child_similarity == 0.72

    @pytest.mark.asyncio
    async def test_no_results(self):
        """Pipeline should return empty list when vector search finds nothing."""
        mock_client = _mock_supabase_rpc([])

        results = await search_parent_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert results == []

    @pytest.mark.asyncio
    async def test_missing_parent_skipped(self):
        """If a parent chunk is not found (wrong org), it should be skipped."""
        child_rows = [
            _make_child_row("c1", "p1", similarity=0.95),
            _make_child_row("c2", "p-missing", similarity=0.80),
        ]
        # Only p1 exists; p-missing is not returned (e.g. different org)
        parent_rows = [_make_parent_row("p1")]

        mock_client = _mock_supabase_full(child_rows, parent_rows)

        results = await search_parent_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        # Only p1 should be returned; p-missing should be silently skipped
        assert len(results) == 1
        assert results[0].id == "p1"


class TestSearchParentChunksHybrid:
    """Tests for the full hybrid parent retrieval pipeline."""

    @pytest.mark.asyncio
    async def test_hybrid_pipeline_aggregates_best_scores(self):
        child_rows = [
            _make_hybrid_child_row("c1", "p1", vector_similarity=0.3, lexical_score=0.9, hybrid_score=0.51, retrieval_source="lexical"),
            _make_hybrid_child_row("c2", "p1", vector_similarity=0.8, lexical_score=0.2, hybrid_score=0.59, retrieval_source="dense"),
            _make_hybrid_child_row("c3", "p2", vector_similarity=0.4, lexical_score=0.6, hybrid_score=0.47, retrieval_source="hybrid"),
        ]
        parent_rows = [_make_parent_row("p1"), _make_parent_row("p2")]
        mock_client = _mock_supabase_full(child_rows, parent_rows)

        results = await search_parent_chunks_hybrid(
            query_embedding=FAKE_EMBEDDING,
            query_text="exact policy term",
            organization_id=FAKE_ORG_ID,
            supabase=mock_client,
        )

        assert len(results) == 2
        p1 = next(r for r in results if r.id == "p1")
        assert p1.best_child_similarity == pytest.approx(0.59)
        assert p1.best_vector_similarity == pytest.approx(0.8)
        assert p1.best_lexical_score == pytest.approx(0.9)
        assert p1.best_hybrid_score == pytest.approx(0.59)
        assert p1.retrieval_source == "hybrid"
        assert len(p1.matched_children) == 2
        assert p1.ingestion_run_id == "run-active"

    @pytest.mark.asyncio
    async def test_top_k_is_unique_parent_budget_and_representatives_are_bounded(self):
        child_rows = [
            _make_hybrid_child_row(
                f"p1-child-{index}",
                "p1",
                hybrid_score=0.99 - index * 0.01,
            )
            for index in range(5)
        ] + [
            _make_hybrid_child_row(
                f"p{index}-child",
                f"p{index}",
                hybrid_score=0.90 - index * 0.01,
            )
            for index in range(2, 13)
        ]
        parent_rows = [_make_parent_row(f"p{index}") for index in range(1, 13)]
        mock_client = _mock_supabase_full(child_rows, parent_rows)

        results = await search_parent_chunks_hybrid(
            query_embedding=FAKE_EMBEDDING,
            query_text="ordinary factual query",
            organization_id=FAKE_ORG_ID,
            top_k=10,
            supabase=mock_client,
        )

        assert [item.id for item in results] == [
            "p1",
            "p2",
            "p3",
            "p4",
            "p5",
            "p6",
            "p7",
            "p8",
            "p9",
            "p10",
        ]
        assert len({item.id for item in results}) == 10
        assert len(results[0].matched_children) <= 2
        rpc_name, params = mock_client.rpc.call_args.args
        assert rpc_name == "match_child_chunks_hybrid_parent_aware_v2"
        assert params["parent_match_count"] == 10

    def test_ingestion_run_metadata_preserves_chat_source_contract(self):
        from app.routers.chat import SourceChunk

        parent = RetrievedParentChunk(
            id="parent-1",
            document_id="document-1",
            document_name="policy.pdf",
            chunk_index=7,
            page_start=3,
            page_end=4,
            best_child_similarity=0.81234,
            ingestion_run_id="run-active",
        )

        source = SourceChunk(
            document_id=parent.document_id,
            document_name=parent.document_name,
            chunk_id=parent.id,
            chunk_index=parent.chunk_index,
            page_start=parent.page_start,
            page_end=parent.page_end,
            score=round(parent.best_child_similarity, 4),
        )

        assert source.model_dump() == {
            "document_id": "document-1",
            "document_name": "policy.pdf",
            "chunk_id": "parent-1",
            "chunk_index": 7,
            "page_start": 3,
            "page_end": 4,
            "score": 0.8123,
        }


# ═══════════════════════════════════════════════════════════════════
# Tests for organization_id enforcement
# ═══════════════════════════════════════════════════════════════════


class TestOrgIsolation:
    """Verify that organization_id is always passed in every DB call."""

    @pytest.mark.asyncio
    async def test_search_sends_org_to_rpc(self):
        """The RPC call MUST include target_org_id."""
        mock_client = _mock_supabase_rpc([])

        await search_child_chunks(
            query_embedding=FAKE_EMBEDDING,
            organization_id="specific-org-123",
            supabase=mock_client,
        )

        rpc_params = mock_client.rpc.call_args[0][1]
        assert rpc_params["target_org_id"] == "specific-org-123"

    @pytest.mark.asyncio
    async def test_fetch_parents_filters_by_org(self):
        """Parent fetch MUST filter by organization_id even with valid IDs."""
        mock_client = _mock_supabase_table([_make_parent_row("p1")])

        await fetch_parent_chunks(
            parent_ids=["p1"],
            organization_id="specific-org-456",
            supabase=mock_client,
        )

        # Verify .eq("organization_id", ...) was called
        table_mock = mock_client.table.return_value
        select_mock = table_mock.select.return_value
        in_mock = select_mock.in_.return_value
        in_mock.eq.assert_called_once_with("organization_id", "specific-org-456")
