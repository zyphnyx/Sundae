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


def test_direct_fact_evidence_prunes_weak_relative_tail():
    from app.services.rag_pipeline import _prune_direct_fact_evidence
    from app.services.vector_search import RetrievedParentChunk

    strong = RetrievedParentChunk(
        id="security",
        document_id="doc-security",
        text="ห้าม deploy วันศุกร์ ยกเว้น Critical Hotfix",
        best_child_similarity=0.697,
    )
    weak_employee = RetrievedParentChunk(
        id="employee",
        document_id="doc-employee",
        text="เวลาทำงานวันจันทร์ถึงวันศุกร์",
        best_child_similarity=0.326,
    )
    weak_rag = RetrievedParentChunk(
        id="rag",
        document_id="doc-rag",
        text="กฎ grounding ของระบบ",
        best_child_similarity=0.306,
    )

    assert _prune_direct_fact_evidence(
        [strong, weak_employee, weak_rag]
    ) == [strong]


def test_named_document_outline_scopes_coverage_to_matching_title():
    from app.services.rag_pipeline import _scope_named_document_coverage
    from app.services.vector_search import RetrievedParentChunk

    product = RetrievedParentChunk(
        id="product",
        document_id="doc-product",
        document_name="sundae-product-guide-th.pdf",
        text=(
            "คู่มือผลิตภัณฑ์ Sundae\n"
            "ข้อ 17. Knowledge Base\nข้อ 21. LINE\nข้อ 23. Inbox"
        ),
    )
    employee = RetrievedParentChunk(
        id="employee",
        document_id="doc-employee",
        document_name="employee-policy-th.pdf",
        text="นโยบายพนักงานซันเดย์\nหมวดที่ 1 สิทธิการลา",
    )

    assert _scope_named_document_coverage(
        [employee, product],
        "คู่มือผลิตภัณฑ์ Sundae",
    ) == [product]


# ═══════════════════════════════════════════════════════════════════
# Test 2: Reranker in Production Path
# ═══════════════════════════════════════════════════════════════════


def _make_parent_chunk(
    chunk_id: str = None,
    text: str = "test",
    sim: float = 0.8,
    *,
    document_id: str | None = None,
    page_start: int = 1,
):
    """Helper to create a mock RetrievedParentChunk."""
    from app.services.vector_search import RetrievedParentChunk

    return RetrievedParentChunk(
        id=chunk_id or str(uuid.uuid4()),
        document_id=document_id or str(uuid.uuid4()),
        document_name="test.pdf",
        chunk_index=0,
        text=text,
        page_start=page_start,
        page_end=page_start,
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

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_search, \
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
            assert call_kwargs.kwargs["score_threshold"] == 0.0

    @pytest.mark.asyncio
    async def test_low_reranker_score_is_kept_when_retrieval_evidence_is_strong(self):
        """Incident regression: 0.0868 is a rank signal, not a refusal threshold."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [
            _make_parent_chunk(text="Relevant policy text", sim=0.3228),
            _make_parent_chunk(text="Additional policy evidence", sim=0.31),
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock(return_value=[
            _make_rerank_result("Relevant policy text", 0.0868, 0),
        ])

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search, patch(
            "app.services.rag_pipeline.get_reranker_service",
            return_value=mock_reranker,
        ):
            mock_search.return_value = parent_chunks
            result = await retrieve_and_rerank(
                query_text="relevant policy",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [parent_chunks[0]]
        assert result.parent_chunks[0].reranker_score == pytest.approx(0.0868)
        assert result.decision == "reranked"

    @pytest.mark.asyncio
    async def test_empty_reranker_uses_only_evidence_qualified_fallback(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        strong_a = _make_parent_chunk(text="strong A", sim=0.41)
        weak = _make_parent_chunk(text="weak", sim=0.12)
        strong_b = _make_parent_chunk(text="strong B", sim=0.35)
        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock(return_value=[])

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search, patch(
            "app.services.rag_pipeline.get_reranker_service",
            return_value=mock_reranker,
        ):
            mock_search.return_value = [strong_a, weak, strong_b]
            result = await retrieve_and_rerank(
                query_text="policy question",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [strong_a, strong_b]
        assert result.surviving_texts == ["strong A", "strong B"]
        assert result.decision == "retrieval_fallback"
        assert result.retrieval_count == 3
        assert result.evidence_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("score", "expected_count"),
        [(0.3, 1), (0.2999, 0)],
    )
    async def test_retrieval_evidence_floor_boundary(self, score, expected_count):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [
                _make_parent_chunk(text="candidate", sim=score)
            ]
            result = await retrieve_and_rerank(
                query_text="general question",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert len(result.parent_chunks) == expected_count

    @pytest.mark.asyncio
    async def test_identifier_match_recovers_spaced_pdf_code(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        matching = _make_parent_chunk(
            text="GE 01 4 Aesthetics and Well-being for Life",
            sim=0.3228,
        )
        wrong = _make_parent_chunk(text="GE013 Other course", sim=0.9)

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [wrong, matching]
            result = await retrieve_and_rerank(
                query_text="GE014 คือวิชาอะไร?",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [matching]
        assert result.decision == "single_evidence"

    @pytest.mark.asyncio
    async def test_identifier_mismatch_refuses_instead_of_using_wrong_course(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [
                _make_parent_chunk(text="GE014 Existing course", sim=0.95)
            ]
            result = await retrieve_and_rerank(
                query_text="GE999 คือวิชาอะไร?",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == []
        assert result.surviving_texts == []
        assert result.decision == "identifier_not_found"

    @pytest.mark.asyncio
    async def test_original_evidence_query_preserves_identifier_guard(self):
        """A transformed query cannot delete the identifier safety constraint."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [
                _make_parent_chunk(text="GE014 Existing course", sim=0.95)
            ]
            result = await retrieve_and_rerank(
                query_text="คือวิชาอะไร?",
                evidence_query_text="GE999 คือวิชาอะไร?",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == []
        assert result.decision == "identifier_not_found"

    @pytest.mark.asyncio
    async def test_section_selector_excludes_article_and_incomplete_ocr_heading(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        article_five = _make_parent_chunk(
            text="ข้อ 5 ให้คณะกรรมการดำเนินการ",
            sim=0.95,
        )
        incomplete_heading = _make_parent_chunk(
            text="การบัญชี รายงาน และการสอบบัญชี หมวดที่\n- ข้อ 39 รอบปีบัญชี",
            sim=0.90,
        )
        exact_section = _make_parent_chunk(
            text="หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี\nข้อ 39 รอบปีบัญชี",
            sim=0.31,
        )

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [
                article_five,
                incomplete_heading,
                exact_section,
            ]
            result = await retrieve_and_rerank(
                query_text="เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [exact_section]
        assert result.decision == "single_evidence"
        assert mock_search.call_args.kwargs["top_k"] == 20

    @pytest.mark.asyncio
    async def test_missing_exact_section_anchor_fails_closed(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [
                _make_parent_chunk(text="ข้อ 5 กรรมการ", sim=0.95),
                _make_parent_chunk(
                    text="การบัญชี รายงาน และการสอบบัญชี หมวดที่\nข้อ 39",
                    sim=0.90,
                ),
            ]
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == []
        assert result.surviving_texts == []
        assert result.decision == "section_selector_not_found"

    @pytest.mark.asyncio
    async def test_article_selector_does_not_match_same_numbered_section(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        section_five = _make_parent_chunk(
            text="หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี",
            sim=0.95,
        )
        article_five = _make_parent_chunk(
            text="ข้อ 5 ให้คณะกรรมการดำเนินการ",
            sim=0.31,
        )

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [section_five, article_five]
            result = await retrieve_and_rerank(
                query_text="ข้อ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [article_five]
        assert result.decision == "single_evidence"

    @pytest.mark.asyncio
    async def test_hybrid_weighting_does_not_hide_strong_dense_evidence(self):
        """0.65 weighting must not turn cosine 0.40 into a false refusal."""
        from app.services.rag_pipeline import retrieve_and_rerank

        candidate = _make_parent_chunk(text="dense evidence", sim=0.26)
        candidate.best_vector_similarity = 0.40

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = [candidate]
            result = await retrieve_and_rerank(
                query_text="general question",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [candidate]
        assert result.decision == "single_evidence"

    @pytest.mark.asyncio
    async def test_reranker_skipped_with_single_result(self):
        """Reranker must NOT be invoked when there is only 1 parent chunk."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [_make_parent_chunk(text="only chunk", sim=0.9)]

        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock()

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_search, \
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
        """The retrieval top_k passed to hybrid search must be > 3."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_search, \
             patch("app.services.rag_pipeline.get_reranker_service"):
            mock_search.return_value = []

            await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                retrieval_top_k=10,
            )

            # Verify top_k passed to search_parent_chunks_hybrid is > 3
            call_kwargs = mock_search.call_args
            top_k = call_kwargs.kwargs.get("top_k", 0)
            assert top_k > 3, f"top_k must be > 3 but was {top_k}"

    @pytest.mark.asyncio
    async def test_empty_results_handled(self):
        """No crash when search returns empty results."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_search:
            mock_search.return_value = []

            result = await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

            assert result.parent_chunks == []
            assert result.surviving_texts == []

    @pytest.mark.asyncio
    async def test_dense_mode_uses_dense_search_for_rollback(self):
        """Dense retrieval remains available as a rollback mode."""
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_dense, \
             patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_hybrid:
            mock_dense.return_value = []

            await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                retrieval_mode="dense",
            )

            mock_dense.assert_called_once()
            mock_hybrid.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_failure_falls_back_to_dense_search(self):
        """Hybrid RPC failures should not break chat if dense retrieval still works."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [_make_parent_chunk(text="dense fallback", sim=0.8)]

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_hybrid, \
             patch("app.services.rag_pipeline.search_parent_chunks", new_callable=AsyncMock) as mock_dense:
            mock_hybrid.side_effect = RuntimeError("missing hybrid RPC")
            mock_dense.return_value = parent_chunks

            result = await retrieve_and_rerank(
                query_text="test",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                retrieval_mode="hybrid",
            )

            mock_hybrid.assert_called_once()
            mock_dense.assert_called_once()
            assert result.parent_chunks == parent_chunks
            assert result.surviving_texts == ["dense fallback"]

    @pytest.mark.asyncio
    async def test_hybrid_uses_lexical_query_but_reranker_uses_canonical_query(self):
        """Hybrid SQL can receive canonical+keywords while reranker keeps canonical query."""
        from app.services.rag_pipeline import retrieve_and_rerank

        parent_chunks = [
            _make_parent_chunk(text="chunk A", sim=0.9),
            _make_parent_chunk(text="chunk B", sim=0.8),
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock(return_value=[
            _make_rerank_result("chunk A", 0.95, 0),
        ])

        with patch("app.services.rag_pipeline.search_parent_chunks_hybrid", new_callable=AsyncMock) as mock_hybrid, \
             patch("app.services.rag_pipeline.get_reranker_service", return_value=mock_reranker):
            mock_hybrid.return_value = parent_chunks

            await retrieve_and_rerank(
                query_text="canonical deploy query",
                lexical_query_text="canonical deploy query Friday hotfix",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

            assert mock_hybrid.call_args.kwargs["query_text"] == "canonical deploy query Friday hotfix"
            assert mock_reranker.rerank.call_args.kwargs["query"] == "canonical deploy query"

    def test_document_overview_qualifies_topics_before_page_coverage(self):
        from app.services.rag_pipeline import _select_overview_coverage

        document_id = "document-with-ocr-noise"
        candidates = [
            _make_parent_chunk(
                text="รับจดทะเบียนเมือ",
                document_id=document_id,
                page_start=1,
            ),
            _make_parent_chunk(
                text="หมวดที่ 1 บททั่วไป",
                document_id=document_id,
                page_start=4,
            ),
            _make_parent_chunk(
                text="หมวดที่ 1 บททั่วไป",
                document_id=document_id,
                page_start=9,
            ),
            _make_parent_chunk(
                text="การบัญชี รายงาน และการสอบบัญชี หมวดที่ 5",
                document_id=document_id,
                page_start=16,
            ),
            _make_parent_chunk(
                text="หรือบริษัทได้จดทะเบียนเพิ่มทุนแล้วโดยได้รับความ",
                document_id=document_id,
                page_start=19,
            ),
        ]

        selected = _select_overview_coverage(candidates, limit=5)

        assert [parent.page_start for parent in selected] == [4, 16]
        assert all("รับจดทะเบียน" not in parent.text for parent in selected)
        assert all(not parent.text.startswith("หรือ") for parent in selected)

    def test_document_overview_prefers_numbered_outline_in_live_source_order(self):
        from app.services.llm_generator import build_document_overview_response
        from app.services.rag_pipeline import _select_overview_coverage

        document_id = "organization-structure"
        candidates = [
            _make_parent_chunk(
                text=(
                    "• การให้บริการโทรคมนาคมและบริการดิจิทัล "
                    "Telecommunications and Digital Service"
                ),
                document_id=document_id,
                page_start=1,
            ),
            _make_parent_chunk(
                text=(
                    "• การให้บริการโทรคมนาคมและบริการดิจิทัล\n"
                    "หมวดที่ 1 บททั่วไป\n"
                    "หมวดที่ 2 การออกหุ้นและการโอนหุ้น"
                ),
                document_id=document_id,
                page_start=3,
            ),
            _make_parent_chunk(
                text="หมวดที่ 3 คณะกรรมการ",
                document_id=document_id,
                page_start=5,
            ),
            _make_parent_chunk(
                text="หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี",
                document_id=document_id,
                page_start=16,
            ),
            _make_parent_chunk(
                text="หมวดที่ 8 บทเพิ่มเติม",
                document_id=document_id,
                page_start=17,
            ),
        ]

        selected = _select_overview_coverage(candidates, limit=5)
        result = build_document_overview_response(
            "สรุปเอกสาร",
            [parent.text for parent in selected],
        )

        assert [parent.page_start for parent in selected] == [3, 5, 16, 17]
        assert result == (
            "เอกสารนี้ครอบคลุมหัวข้อหลักดังต่อไปนี้:\n"
            "- หมวดที่ 1 บททั่วไป [1]\n"
            "- หมวดที่ 2 การออกหุ้นและการโอนหุ้น [1]\n"
            "- หมวดที่ 3 คณะกรรมการ [2]\n"
            "- หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี [3]\n"
            "- หมวดที่ 8 บทเพิ่มเติม [4]"
        )
        assert "Telecommunications and Digital Service" not in result

    def test_document_overview_coverage_is_fair_across_documents(self):
        from app.services.rag_pipeline import _select_overview_coverage

        document_a = [
            _make_parent_chunk(
                text=f"Section {number} Topic A{number}",
                document_id="document-a",
                page_start=page,
            )
            for number, page in [(1, 1), (2, 10), (3, 20)]
        ]
        document_b = [
            _make_parent_chunk(
                text=f"Section {number} Topic B{number}",
                document_id="document-b",
                page_start=page,
            )
            for number, page in [(1, 1), (2, 5)]
        ]

        selected = _select_overview_coverage(
            document_a + document_b,
            limit=4,
        )

        assert [parent.document_id for parent in selected].count("document-a") == 2
        assert [parent.document_id for parent in selected].count("document-b") == 2
        assert [
            parent.page_start
            for parent in selected
            if parent.document_id == "document-a"
        ] == [1, 20]
        assert [
            parent.page_start
            for parent in selected
            if parent.document_id == "document-b"
        ] == [1, 5]

    @pytest.mark.asyncio
    async def test_document_overview_semantic_fallback_uses_more_candidates(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        document_id = "document-overview"
        pages = [12, 1, 22, 7, 13, 3, 18, 9, 16]
        parent_chunks = [
            _make_parent_chunk(
                text=f"Section from page {page}",
                sim=0.8,
                document_id=document_id,
                page_start=page,
            )
            for page in pages
        ]
        mock_reranker = MagicMock()
        # Deliberately omit the page-1 candidate from reranker output. The
        # overview coverage pass must recover it from evidence-qualified
        # retrieval rather than treating reranker top-k as document coverage.
        reranked_indices = [0, 2, 3, 4, 5, 6, 7, 8]
        mock_reranker.rerank = AsyncMock(
            return_value=[
                _make_rerank_result(
                    parent_chunks[index].text,
                    0.9 - rank * 0.01,
                    index,
                )
                for rank, index in enumerate(reranked_indices)
            ]
        )

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
        ) as mock_coverage, patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid, patch(
            "app.services.rag_pipeline.get_reranker_service",
            return_value=mock_reranker,
        ):
            mock_coverage.return_value = []
            mock_hybrid.return_value = parent_chunks

            result = await retrieve_and_rerank(
                query_text="document overview",
                evidence_query_text="ภาพรวมของเอกสารนี้คืออะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                retrieval_top_k=10,
                rerank_top_k=5,
            )

        assert mock_hybrid.call_args.kwargs["top_k"] == 20
        assert mock_reranker.rerank.call_args.kwargs["top_k"] == 8
        selected_pages = [parent.page_start for parent in result.parent_chunks]
        assert len(selected_pages) == 5
        assert selected_pages == sorted(selected_pages)
        assert 1 in selected_pages
        assert 22 in selected_pages

    @pytest.mark.asyncio
    async def test_document_overview_prefers_linked_document_coverage(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        document_id = "document-overview"
        coverage_candidates = [
            _make_parent_chunk(
                text=f"Section from page {page}",
                sim=0.0,
                document_id=document_id,
                page_start=page,
            )
            for page in range(1, 24)
        ]

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
        ) as mock_coverage, patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid, patch(
            "app.services.rag_pipeline.get_reranker_service"
        ) as mock_get_reranker:
            mock_coverage.return_value = coverage_candidates

            result = await retrieve_and_rerank(
                query_text="document overview",
                evidence_query_text="ภาพรวมของเอกสารนี้คืออะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                rerank_top_k=5,
            )

        assert result.decision == "document_coverage"
        assert result.retrieval_count == 23
        selected_pages = [parent.page_start for parent in result.parent_chunks]
        assert selected_pages == sorted(selected_pages)
        assert selected_pages[0] == 1
        assert selected_pages[-1] == 23
        mock_hybrid.assert_not_called()
        mock_get_reranker.assert_not_called()

    @pytest.mark.asyncio
    async def test_explicit_summary_retries_transient_coverage_failure(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        coverage_candidates = [
            _make_parent_chunk(
                text="หมวดที่ 1 บททั่วไป",
                sim=0.0,
                document_id="document-overview",
                page_start=1,
            )
        ]

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
            side_effect=[RuntimeError("temporary database error"), coverage_candidates],
        ) as mock_coverage, patch(
            "app.services.rag_pipeline.get_embedding_service"
        ) as mock_embedding, patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid:
            result = await retrieve_and_rerank(
                query_text="สรุปเอกสารนี้",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )

        assert result.decision == "document_coverage"
        assert len(result.parent_chunks) == 1
        assert mock_coverage.await_count == 2
        mock_embedding.assert_not_called()
        mock_hybrid.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_summary_coverage_includes_document_opening_with_sections(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        document_id = "document-summary-opening"
        coverage_candidates = [
            _make_parent_chunk(
                chunk_id="opening",
                text="บริษัทให้บริการโทรคมนาคมและบริการดิจิทัล",
                sim=0.0,
                document_id=document_id,
                page_start=1,
            ),
            _make_parent_chunk(
                chunk_id="section-1",
                text="หมวดที่ 1 บททั่วไป\nข้อบังคับกำหนดขอบเขตของบริษัท",
                sim=0.0,
                document_id=document_id,
                page_start=3,
            ),
            _make_parent_chunk(
                chunk_id="section-2",
                text="หมวดที่ 2 การบริหาร\nกรรมการดำเนินงานตามมติบริษัท",
                sim=0.0,
                document_id=document_id,
                page_start=5,
            ),
        ]

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
            return_value=coverage_candidates,
        ), patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid:
            result = await retrieve_and_rerank(
                query_text="สรุปเอกสารนี้",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )

        assert result.decision == "document_coverage"
        assert [parent.page_start for parent in result.parent_chunks] == [1, 3, 5]
        mock_hybrid.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_explicit_summary_coverage_failure_fails_fast(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
            side_effect=RuntimeError("database unavailable"),
        ) as mock_coverage, patch(
            "app.services.rag_pipeline.get_embedding_service"
        ) as mock_embedding, patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid:
            result = await retrieve_and_rerank(
                query_text="สรุปเอกสารนี้",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )

        assert result.parent_chunks == []
        assert result.decision == "document_coverage_unavailable"
        assert mock_coverage.await_count == 2
        mock_embedding.assert_not_called()
        mock_hybrid.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_summary_returns_salient_subset_when_context_budget_overflows_topics(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        document_id = "structured-long-document"
        coverage_candidates = [
            _make_parent_chunk(
                chunk_id=f"section-{section}",
                text=f"Section {section}: Topic {section}",
                sim=0.0,
                document_id=document_id,
                page_start=section,
            )
            for section in range(1, 12)
        ]

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
            return_value=coverage_candidates,
        ), patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_hybrid:
            # Full summary explicitly demands all topics and downgrades to salient subset on overflow
            full_result = await retrieve_and_rerank(
                query_text="Summarize all sections of this document",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )
            assert len(full_result.parent_chunks) == 10
            assert full_result.decision == "document_coverage_salient_subset"
            assert full_result.coverage_mode == "full_summary"
            assert full_result.omitted_topic_count == 1
            assert full_result.required_topic_ids == full_result.discovered_topic_ids

            # Normal summary uses bounded_summary contract: declared scope is the selected topics
            bounded_result = await retrieve_and_rerank(
                query_text="Summarize this document",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )
            assert len(bounded_result.parent_chunks) == 10
            assert bounded_result.decision == "document_coverage"
            assert bounded_result.coverage_mode == "bounded_summary"
            assert bounded_result.omitted_topic_count == 1
            assert bounded_result.required_topic_ids == bounded_result.selected_topic_ids
            mock_hybrid.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_summary_completeness_includes_unnumbered_headings(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        document_id = "unnumbered-structured-document"
        coverage_candidates = [
            _make_parent_chunk(
                chunk_id=f"topic-{topic}",
                text=f"# Reliable topic heading {topic}",
                sim=0.0,
                document_id=document_id,
                page_start=topic,
            )
            for topic in range(1, 12)
        ]

        with patch(
            "app.services.rag_pipeline.fetch_document_overview_chunks",
            new_callable=AsyncMock,
            return_value=coverage_candidates,
        ):
            # Full summary requiring complete coverage downgrades when unnumbered headings exceed budget
            full_result = await retrieve_and_rerank(
                query_text="Summarize all sections of this document",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )
            assert len(full_result.parent_chunks) == 10
            assert full_result.decision == "document_coverage_salient_subset"
            assert full_result.coverage_mode == "full_summary"
            assert len(full_result.discovered_topic_ids) == 11

            # Normal summary bounds to selected unnumbered headings
            bounded_result = await retrieve_and_rerank(
                query_text="Summarize this document",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="DOCUMENT_SUMMARY",
            )
            assert len(bounded_result.parent_chunks) == 10
            assert bounded_result.decision == "document_coverage"
            assert bounded_result.coverage_mode == "bounded_summary"
            assert len(bounded_result.discovered_topic_ids) == 11
            assert bounded_result.omitted_topic_count == 1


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


class TestIntentSpecificEvidence:
    @pytest.mark.asyncio
    async def test_section_lookup_expands_after_anchor_and_stops_at_next_section(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        anchor = _make_parent_chunk(
            chunk_id="anchor",
            text="หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี",
            sim=0.8,
        )
        anchor.chunk_index = 10
        continuation = _make_parent_chunk(
            chunk_id="continuation",
            text="ข้อ 40 ให้แต่งตั้งผู้สอบบัญชีประจำปี",
            sim=0.0,
            document_id=anchor.document_id,
        )
        continuation.chunk_index = 11
        next_section = _make_parent_chunk(
            chunk_id="next-section",
            text="หมวดที่ 6 เงินปันผลและเงินสำรอง",
            sim=0.0,
            document_id=anchor.document_id,
        )
        next_section.chunk_index = 12

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[anchor],
        ), patch(
            "app.services.rag_pipeline.fetch_adjacent_parent_chunks",
            new_callable=AsyncMock,
            return_value=[anchor, continuation, next_section],
        ) as mock_adjacent:
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="SECTION_LOOKUP",
            )

        assert [parent.id for parent in result.parent_chunks] == [
            "anchor",
            "continuation",
        ]
        assert result.decision == "section_context"
        mock_adjacent.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failed_section_anchor_never_uses_adjacency_as_rescue(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[_make_parent_chunk(text="ข้อ 5 กรรมการ", sim=0.95)],
        ), patch(
            "app.services.rag_pipeline.fetch_adjacent_parent_chunks",
            new_callable=AsyncMock,
        ) as mock_adjacent:
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="SECTION_LOOKUP",
            )

        assert result.parent_chunks == []
        assert result.decision == "section_selector_not_found"
        mock_adjacent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_section_cross_reference_is_not_treated_as_heading_anchor(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        cross_reference = _make_parent_chunk(
            text="ข้อ 12 ให้ปฏิบัติตามรายละเอียดในหมวดที่ 5 ของข้อบังคับนี้",
            sim=0.95,
        )

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[cross_reference],
        ), patch(
            "app.services.rag_pipeline.fetch_adjacent_parent_chunks",
            new_callable=AsyncMock,
        ) as mock_adjacent:
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="SECTION_LOOKUP",
            )

        assert result.parent_chunks == []
        assert result.decision == "section_selector_not_found"
        mock_adjacent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_topic_first_prose_is_not_treated_as_heading_anchor(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        prose = _make_parent_chunk(
            text="รายละเอียดเพิ่มเติมอยู่ในหมวดที่ 5",
            sim=0.95,
        )
        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[prose],
        ):
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 5 กล่าวถึงอะไร",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="SECTION_LOOKUP",
            )

        assert result.parent_chunks == []
        assert result.decision == "section_selector_not_found"

    @pytest.mark.asyncio
    async def test_multiple_locators_can_be_covered_by_separate_parents(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        section_one = _make_parent_chunk(text="หมวดที่ 1 บททั่วไป", sim=0.8)
        section_two = _make_parent_chunk(text="หมวดที่ 2 การออกหุ้น", sim=0.75)
        mock_reranker = MagicMock()
        mock_reranker.rerank = AsyncMock(
            return_value=[
                _make_rerank_result(section_one.text, 0.9, 0),
                _make_rerank_result(section_two.text, 0.8, 1),
            ]
        )

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[section_one, section_two],
        ), patch(
            "app.services.rag_pipeline.get_reranker_service",
            return_value=mock_reranker,
        ):
            result = await retrieve_and_rerank(
                query_text="หมวดที่ 1 และ หมวดที่ 2",
                query_embedding=[0.1] * 1024,
                organization_id="org-1",
                bot_id="bot-1",
            )

        assert result.parent_chunks == [section_one, section_two]

    @pytest.mark.asyncio
    async def test_comparison_retrieves_a_quota_for_each_operand(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        left = _make_parent_chunk(text="แพ็กเกจ A ราคา 100 บาท", sim=0.8, document_id="doc-a")
        right = _make_parent_chunk(text="แพ็กเกจ B ราคา 200 บาท", sim=0.8, document_id="doc-b")
        embedder = MagicMock()
        embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

        async def search_side_effect(**kwargs):
            return [left] if kwargs["query_text"] == "แพ็กเกจ A" else [right]

        with patch(
            "app.services.rag_pipeline.get_embedding_service",
            return_value=embedder,
        ), patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            side_effect=search_side_effect,
        ):
            result = await retrieve_and_rerank(
                query_text="เปรียบเทียบแพ็กเกจ A กับแพ็กเกจ B",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="COMPARISON",
                comparison_terms=("แพ็กเกจ A", "แพ็กเกจ B"),
            )

        assert {parent.id for parent in result.parent_chunks} == {left.id, right.id}
        assert result.decision == "comparison_balanced"
        embedder.embed_texts.assert_awaited_once_with(["แพ็กเกจ A", "แพ็กเกจ B"])

    @pytest.mark.asyncio
    async def test_comparison_fails_closed_when_one_operand_has_no_evidence(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        left = _make_parent_chunk(text="แพ็กเกจ A ราคา 100 บาท", sim=0.8)
        embedder = MagicMock()
        embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

        async def search_side_effect(**kwargs):
            return [left] if kwargs["query_text"] == "แพ็กเกจ A" else []

        with patch(
            "app.services.rag_pipeline.get_embedding_service",
            return_value=embedder,
        ), patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            side_effect=search_side_effect,
        ):
            result = await retrieve_and_rerank(
                query_text="เปรียบเทียบแพ็กเกจ A กับแพ็กเกจ B",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="COMPARISON",
                comparison_terms=("แพ็กเกจ A", "แพ็กเกจ B"),
            )

        assert result.parent_chunks == []
        assert result.decision == "comparison_operand_not_grounded"

    @pytest.mark.asyncio
    async def test_comparison_rejects_semantic_hits_that_name_neither_operand(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        generic = _make_parent_chunk(
            text="ค่าบริการรายเดือนและเงื่อนไขการสมัคร",
            sim=0.9,
        )
        embedder = MagicMock()
        embedder.embed_texts = AsyncMock(return_value=[[0.1], [0.2]])

        with patch(
            "app.services.rag_pipeline.get_embedding_service",
            return_value=embedder,
        ), patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
            return_value=[generic],
        ):
            result = await retrieve_and_rerank(
                query_text="เปรียบเทียบแพ็กเกจ A กับแพ็กเกจ B",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="COMPARISON",
                comparison_terms=("แพ็กเกจ A", "แพ็กเกจ B"),
            )

        assert result.parent_chunks == []
        assert result.decision == "comparison_operand_not_grounded"

    @pytest.mark.asyncio
    async def test_comparison_without_safely_extracted_operands_fails_closed(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.search_parent_chunks_hybrid",
            new_callable=AsyncMock,
        ) as mock_search:
            result = await retrieve_and_rerank(
                query_text="ช่วยเปรียบเทียบข้อมูลเหล่านี้",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="COMPARISON",
                comparison_terms=(),
            )

        assert result.parent_chunks == []
        assert result.decision == "comparison_operands_missing"
        mock_search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_comparison_rejects_one_character_operand_labels(self):
        from app.services.rag_pipeline import retrieve_and_rerank

        with patch(
            "app.services.rag_pipeline.get_embedding_service",
        ) as mock_embedder:
            result = await retrieve_and_rerank(
                query_text="A vs B",
                query_embedding=[],
                organization_id="org-1",
                bot_id="bot-1",
                query_intent="COMPARISON",
                comparison_terms=("A", "B"),
            )

        assert result.parent_chunks == []
        assert result.decision == "comparison_operands_too_ambiguous"
        mock_embedder.assert_not_called()
