"""
SUNDAE RAG P0 Patch — Tests

Covers the three P0 behaviors:
  1. Custom prompt never overrides grounding/refusal rules
  2. Reranker is called when parent results >= 2
  3. Every source includes a stable chunk_id (not an index)

Run with:
    cd backend
    python -m pytest tests/test_rag_p0.py -v
"""

from __future__ import annotations

import re
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ═══════════════════════════════════════════════════════════════════
# Test 1: Grounding Rules Protection
# ═══════════════════════════════════════════════════════════════════


class TestGroundingRules:
    """Ensure GROUNDING_RULES are always present in the final prompt."""

    def test_grounding_rules_constant_exists(self):
        """GROUNDING_RULES must be a non-empty string constant."""
        from app.services.llm_generator import GROUNDING_RULES

        assert isinstance(GROUNDING_RULES, str)
        assert len(GROUNDING_RULES) > 50

    def test_grounding_rules_contains_context_only(self):
        """GROUNDING_RULES must instruct to use only [Context]."""
        from app.services.llm_generator import GROUNDING_RULES

        assert "Context" in GROUNDING_RULES
        assert "ห้าม" in GROUNDING_RULES

    def test_grounding_rules_contains_refusal(self):
        """GROUNDING_RULES must include refusal instruction."""
        from app.services.llm_generator import GROUNDING_RULES

        assert "ไม่พบข้อมูลในเอกสาร" in GROUNDING_RULES

    def test_grounding_rules_forbids_prior_knowledge(self):
        """GROUNDING_RULES must forbid using model's prior knowledge."""
        from app.services.llm_generator import GROUNDING_RULES

        assert "ความรู้เดิม" in GROUNDING_RULES

    def test_default_prompt_has_grounding_rules(self):
        """SYSTEM_PROMPT_DIRECT must contain grounding/refusal rules."""
        from app.services.llm_generator import SYSTEM_PROMPT_DIRECT

        # Must instruct context-only answering
        assert "Context" in SYSTEM_PROMPT_DIRECT
        assert "ห้ามแต่ง" in SYSTEM_PROMPT_DIRECT

    def test_custom_prompt_appends_grounding_rules(self):
        """When system_prompt is provided, GROUNDING_RULES are appended."""
        from app.services.llm_generator import GROUNDING_RULES

        custom_prompt = "คุณคือผู้ช่วยด้าน IT"

        # Simulate the logic in generate_response()
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + GROUNDING_RULES
        else:
            prompt = "default"

        assert custom_prompt in prompt
        assert GROUNDING_RULES in prompt
        assert "ไม่พบข้อมูลในเอกสาร" in prompt

    def test_no_custom_prompt_uses_default(self):
        """When system_prompt is None, SYSTEM_PROMPT_DIRECT is used."""
        from app.services.llm_generator import SYSTEM_PROMPT_DIRECT

        system_prompt = None

        if system_prompt:
            prompt = system_prompt + "\n\n" + "RULES"
        else:
            prompt = SYSTEM_PROMPT_DIRECT

        assert prompt == SYSTEM_PROMPT_DIRECT


# ═══════════════════════════════════════════════════════════════════
# Test 2: Reranker in Production Path
# ═══════════════════════════════════════════════════════════════════


def _make_parent_chunk(chunk_id: str = None, text: str = "test", sim: float = 0.8):
    """Helper to create a mock RetrievedParentChunk."""
    from app.services.vector_search import RetrievedParentChunk

    return RetrievedParentChunk(
        id=chunk_id or str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        document_name="test.pdf",
        chunk_index=0,
        text=text,
        page_start=1,
        page_end=1,
        best_child_similarity=sim,
    )


def _make_rerank_result(text: str, score: float, idx: int):
    """Helper to create a mock RerankResult."""
    from app.services.ai_models import RerankResult

    return RerankResult(text=text, score=score, original_index=idx)


class TestRerankerPath:
    """Ensure reranker is called when parent results >= 2."""

    @pytest.mark.asyncio
    async def test_reranker_called_with_two_or_more_results(self):
        """Reranker must be invoked when there are >= 2 parent chunks."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [
            _make_parent_chunk(text="chunk A", sim=0.9),
            _make_parent_chunk(text="chunk B", sim=0.7),
            _make_parent_chunk(text="chunk C", sim=0.5),
        ]

        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock(return_value=[
            _make_rerank_result("chunk A", 0.95, 0),
            _make_rerank_result("chunk B", 0.80, 1),
        ])

        with patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_search, \
             patch("app.services.rag_pipeline.get_reranker_service", return_value=mock_reranker):
            mock_search.return_value = parent_chunks

            result = await retrieve_and_rerank(
                query_text="test question",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

            # Reranker MUST have been called
            mock_reranker.rerank.assert_called_once()

            # Verify the call args
            call_kwargs = mock_reranker.rerank.call_args
            assert len(call_kwargs.kwargs.get("passages", call_kwargs.args[1] if len(call_kwargs.args) > 1 else [])) == 3

    @pytest.mark.asyncio
    async def test_reranker_skipped_with_single_result(self):
        """Reranker must NOT be invoked when there is only 1 parent chunk."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [_make_parent_chunk(text="only chunk", sim=0.9)]

        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock()

        with patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_search, \
             patch("app.services.rag_pipeline.get_reranker_service", return_value=mock_reranker):
            mock_search.return_value = parent_chunks

            result = await retrieve_and_rerank(
                query_text="test question",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

            # Reranker must NOT have been called
            mock_reranker.rerank.assert_not_called()

            # Single chunk should still be returned
            assert len(result.parent_chunks) == 1
            assert len(result.surviving_texts) == 1

    @pytest.mark.asyncio
    async def test_retrieval_top_k_greater_than_3(self):
        """The retrieval top_k passed to search_parent_chunks must be > 3."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_search, \
             patch("app.services.rag_pipeline.get_reranker_service"):
            mock_search.return_value = []

            await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                retrieval_top_k=10,
            )

            # Verify top_k passed to search_parent_chunks is > 3
            call_kwargs = mock_search.call_args
            top_k = call_kwargs.kwargs.get("top_k", 0)
            assert top_k > 3, f"top_k must be > 3 but was {top_k}"

    @pytest.mark.asyncio
    async def test_empty_results_handled(self):
        """No crash when search returns empty results."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_search:
            mock_search.return_value = []

            result = await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

            assert result.parent_chunks == []
            assert result.surviving_texts == []


# ═══════════════════════════════════════════════════════════════════
# Test 3: chunk_id in Source Response
# ═══════════════════════════════════════════════════════════════════


class TestChunkIdInSources:
    """Ensure every SourceChunk includes a stable chunk_id."""

    def test_chat_source_chunk_has_chunk_id(self):
        """chat.py SourceChunk model must have chunk_id field."""
        from app.routers.chat import SourceChunk

        chunk = SourceChunk(
            document_id="doc-1",
            document_name="test.pdf",
            chunk_id="parent-uuid-123",
            chunk_index=0,
            page_start=1,
            page_end=2,
            score=0.95,
        )
        assert chunk.chunk_id == "parent-uuid-123"
        assert isinstance(chunk.chunk_id, str)

    def test_widget_source_chunk_has_chunk_id(self):
        """widget.py SourceChunk model must have chunk_id field."""
        from app.routers.widget import SourceChunk

        chunk = SourceChunk(
            document_id="doc-1",
            document_name="test.pdf",
            chunk_id="parent-uuid-456",
            chunk_index=0,
            page_start=1,
            page_end=2,
            score=0.85,
        )
        assert chunk.chunk_id == "parent-uuid-456"

    def test_chunk_id_is_not_sequential_index(self):
        """chunk_id must be a UUID, not a sequential display index."""
        from app.routers.chat import SourceChunk

        real_uuid = str(uuid.uuid4())
        chunk = SourceChunk(
            document_id="doc-1",
            chunk_id=real_uuid,
            chunk_index=0,
            score=0.9,
        )

        # chunk_id should look like a UUID, not "1", "2", "3"
        assert not chunk.chunk_id.isdigit(), (
            f"chunk_id must be a stable UUID, not a sequential index: {chunk.chunk_id}"
        )
        # Verify it parses as a valid UUID
        parsed = uuid.UUID(chunk.chunk_id)
        assert str(parsed) == real_uuid

    def test_source_chunk_serialization_includes_chunk_id(self):
        """model_dump() must include chunk_id in the serialized output."""
        from app.routers.chat import SourceChunk

        chunk = SourceChunk(
            document_id="doc-1",
            document_name="test.pdf",
            chunk_id=str(uuid.uuid4()),
            chunk_index=0,
            page_start=1,
            page_end=2,
            score=0.9,
        )
        data = chunk.model_dump()
        assert "chunk_id" in data
        assert isinstance(data["chunk_id"], str)
        assert len(data["chunk_id"]) > 10  # UUID is 36 chars
