"""
Unit tests for the RAG Chat Router (Task 6.6.2).

Uses mocked services to test the full RAG pipeline without
requiring a live database, GPU, or Ollama instance.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.ai_models import RerankResult
from app.services.grounded_answer import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services.evidence_slots import SlotEvidenceBinding
from app.services.llm_generator import NO_EVIDENCE_MESSAGE
from app.services.query_orchestrator import build_query_plan
from app.services.vector_search import RetrievedParentChunk
from app.core.auth import require_approved, CurrentUser
from app.routers import chat as chat_router


# ── Helpers ──────────────────────────────────────────────────────

FAKE_ORG_ID = "org-001-test"
FAKE_SESSION_ID = "session-001-test"
FAKE_EMBEDDING = [0.1] * 1024

# Create a fake CurrentUser to bypass auth
fake_user = CurrentUser(
    id="user-001",
    email="test@sundae.com",
    role="user",
    is_approved=True,
    organization_id=FAKE_ORG_ID,
    first_name="Test",
    last_name="User",
    active_org_id=FAKE_ORG_ID,
)

async def override_require_approved():
    return fake_user

@pytest.fixture(autouse=True)
def setup_dependency_overrides():
    old_override = app.dependency_overrides.get(require_approved)
    app.dependency_overrides[require_approved] = override_require_approved
    yield
    if old_override is None:
        if require_approved in app.dependency_overrides:
            del app.dependency_overrides[require_approved]
    else:
        app.dependency_overrides[require_approved] = old_override


@pytest.fixture(autouse=True)
def use_legacy_plan_fixture_for_router_unit_tests(monkeypatch):
    """These tests isolate delivery; semantic planning has its own suite."""
    import app.core.config as app_config

    monkeypatch.setenv("RAG_ANSWER_PATH", "legacy")
    monkeypatch.setattr(
        app_config,
        "_settings",
        app_config.get_settings().model_copy(update={"rag_answer_path": "legacy"}),
    )

    async def planner(**kwargs):
        return build_query_plan(
            kwargs["user_query"],
            previous_query=kwargs.get("previous_query"),
        )

    monkeypatch.setattr(chat_router, "_build_live_query_plan", planner)



def _make_parent_result(
    parent_id: str = "p1",
    doc_id: str = "doc-001",
    chunk_index: int = 0,
    text: str = "เนื้อหาทดสอบจากเอกสาร",
    similarity: float = 0.92,
) -> RetrievedParentChunk:
    """Create a fake RetrievedParentChunk."""
    return RetrievedParentChunk(
        id=parent_id,
        document_id=doc_id,
        document_name="doc_test.pdf",
        chunk_index=chunk_index,
        text=text,
        page_start=1,
        page_end=2,
        best_child_similarity=similarity,
    )


def _bind_parent_to_plan(
    parent: RetrievedParentChunk,
    plan,
    *,
    surface: str | None = None,
) -> RetrievedParentChunk:
    """Represent a validated source-unit acquisition in a router fixture."""

    slot_plan = plan.evidence_slot_plan
    source_surface = surface or parent.text
    start = parent.text.find(source_surface)
    assert start >= 0, source_surface
    end = start + len(source_surface)
    bindings = []
    for slot in slot_plan.required_slots:
        subject = str(getattr(slot, "subject", "") or "").strip()
        bindings.append(
            SlotEvidenceBinding(
                slot_id=slot.slot_id,
                evidence_id=parent.id,
                source_unit_id=f"{parent.id}:span:{start}:{end}",
                parent_id=parent.id,
                raw_surface=source_surface,
                normalized_surface=source_surface,
                display_surface=source_surface,
                document_id=parent.document_id,
                page_start=parent.page_start,
                page_end=parent.page_end,
                start_offset=start,
                end_offset=end,
                entity_key=(
                    subject
                    if subject and subject.casefold() in parent.text.casefold()
                    else None
                ),
                binding_kind="validated_parent_span",
            )
        )
    return replace(parent, slot_evidence_bindings=tuple(bindings))


def _make_rerank_result(
    text: str = "เนื้อหาทดสอบจากเอกสาร",
    score: float = 0.85,
    original_index: int = 0,
) -> RerankResult:
    """Create a fake RerankResult."""
    return RerankResult(text=text, score=score, original_index=original_index)


def _mock_supabase_for_chat() -> MagicMock:
    """Create a mock Supabase client for chat session/message logging."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.data = [{"id": "test"}]

    mock_execute = AsyncMock(return_value=mock_response)
    mock_upsert = MagicMock()
    mock_upsert.execute = mock_execute
    mock_insert = MagicMock()
    mock_insert.execute = AsyncMock(return_value=mock_response)

    mock_table = MagicMock()
    mock_table.upsert.return_value = mock_upsert
    mock_table.insert.return_value = mock_insert
    mock_client.table.return_value = mock_table

    return mock_client


# ── Test Class ───────────────────────────────────────────────────

client = TestClient(app, raise_server_exceptions=False)


class TestChatAsk:
    """Tests for POST /api/chat/ask."""

    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_valid_query_returns_answer(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate
    ):
        """Valid query → should return 200 with answer and sources."""
        # Setup mocks
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
        query = "บริษัทมีข้อมูลอะไร"
        plan = build_query_plan(query)
        parent = _bind_parent_to_plan(
            _make_parent_result(text="บริษัทมีข้อมูลทดสอบจากเอกสาร"),
            plan,
        )
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        mock_generate.return_value = "บริษัทมีข้อมูลทดสอบจากเอกสาร [1]"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": query,
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "- บริษัทมีข้อมูลทดสอบจากเอกสาร [1]"
        assert len(data["sources"]) == 1
        assert data["sources"][0]["document_id"] == "doc-001"
        assert data["sources"][0]["chunk_id"] == "p1"

    def test_empty_query_returns_400(self):
        """Empty query string → should return 422 (Pydantic validation)."""
        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        # Pydantic min_length=1 returns 422 for empty strings
        assert response.status_code == 422

    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_no_documents_found(self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate):
        """No vector search results → LLM receives empty context → graceful response."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
        mock_rag.return_value = RerankedResult(parent_chunks=[], surviving_texts=[])
        mock_generate.return_value = "ไม่พบข้อมูลในเอกสาร"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "คำถามที่ไม่มีคำตอบ",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "ไม่พบข้อมูล" in data["answer"]
        assert data["sources"] == []

    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_refusal_variant_is_canonical_and_has_no_sources(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate
    ):
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult

        parent = _make_parent_result(text="บริษัทมีข้อมูลทดสอบจากเอกสาร")
        mock_rag.return_value = RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
        )
        mock_generate.return_value = "ไม่พบข้อมูลที่เกี่ยวข้องในเอกสาร [1] [2]"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        assert response.json()["answer"] == "ไม่พบข้อมูลในเอกสาร"
        assert response.json()["sources"] == []

    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_org_id_passed_to_all_services(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate
    ):
        """Verify organization_id is passed to retrieve_and_rerank."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "specific-bot-999", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        mock_generate.return_value = "คำตอบ"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "คำถาม",
                "organization_id": "specific-org-999",
                "bot_id": "specific-bot-999",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200

        # Verify org_id and bot_id passed to retrieve_and_rerank
        mock_rag.assert_called_once()
        call_kwargs = mock_rag.call_args.kwargs
        assert call_kwargs.get("organization_id") == "specific-org-999"
        assert call_kwargs.get("bot_id") == "specific-bot-999"

    @patch("app.routers.chat.transform_query", new_callable=AsyncMock)
    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_query_transform_feeds_embedding_and_retrieval_but_not_generation(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate, mock_transform
    ):
        """Transformed query is for retrieval only; final answer keeps original query."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}
        mock_transform.return_value = SimpleNamespace(
            canonical_query="canonical LINE token query",
            lexical_query="canonical LINE token query LINE token",
        )

        from app.services.rag_pipeline import RerankedResult
        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])
        mock_generate.return_value = "answer"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "please help with LINE token",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        mock_embedder.embed_query.assert_awaited_once_with("canonical LINE token query")
        rag_kwargs = mock_rag.call_args.kwargs
        assert rag_kwargs["query_text"] == "canonical LINE token query"
        assert rag_kwargs["lexical_query_text"] == "canonical LINE token query LINE token"
        assert rag_kwargs["evidence_query_text"] == "please help with LINE token"
        assert mock_generate.call_args.kwargs["user_query"] == "please help with LINE token"

    @patch("app.routers.chat.transform_query", new_callable=AsyncMock)
    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_document_overview_skips_transform_and_embedding(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate, mock_transform
    ):
        """Whole-document intent should use coverage retrieval without loading AI models."""
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult

        parent = _make_parent_result(text="Document title and section overview")
        mock_rag.return_value = RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
        )
        mock_generate.return_value = "Document overview [1]"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "What is this document about?",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        mock_transform.assert_not_awaited()
        mock_get_emb.assert_not_called()
        rag_kwargs = mock_rag.call_args.kwargs
        assert rag_kwargs["query_embedding"] == []
        assert rag_kwargs["query_text"] == "What is this document about?"
        assert rag_kwargs["evidence_query_text"] == "What is this document about?"

    @patch("app.routers.chat.transform_query", new_callable=AsyncMock)
    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_query_transform_exception_falls_back_to_original_query(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate, mock_transform
    ):
        """A broken transformer must not break chat."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}
        mock_transform.side_effect = RuntimeError("transform down")

        from app.services.rag_pipeline import RerankedResult
        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])
        mock_generate.return_value = "answer"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "raw fallback query",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        mock_embedder.embed_query.assert_awaited_once_with("raw fallback query")
        rag_kwargs = mock_rag.call_args.kwargs
        assert rag_kwargs["query_text"] == "raw fallback query"
        assert rag_kwargs["lexical_query_text"] == "raw fallback query"
        assert rag_kwargs["evidence_query_text"] == "raw fallback query"

    @patch("app.routers.chat.get_supabase")
    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_session_logging(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate, mock_get_sb
    ):
        """When session_id is provided, messages should be logged to DB."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
        query = "บริษัทมีข้อมูลอะไร"
        plan = build_query_plan(query)
        parent = _bind_parent_to_plan(
            _make_parent_result(text="บริษัทมีข้อมูลทดสอบจากเอกสาร"),
            plan,
        )
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        mock_generate.return_value = f"{parent.text} [1]"

        mock_sb = _mock_supabase_for_chat()
        mock_get_sb.return_value = mock_sb

        # Also mock verify_session_access
        with patch("app.routers.chat.verify_session_access", new_callable=AsyncMock):
            response = client.post(
                "/api/chat/ask",
                json={
                    "user_query": query,
                    "organization_id": FAKE_ORG_ID,
                    "bot_id": "bot-001-test",
                    "platform_user_id": "user-001-test",
                    "platform_source": "web",
                    "session_id": FAKE_SESSION_ID,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == FAKE_SESSION_ID

        # Verify upsert was called for chat_sessions
        mock_sb.table.assert_any_call("chat_sessions")

        # Verify inserts were called for chat_messages (user + assistant)
        mock_sb.table.assert_any_call("chat_messages")
        inserted_rows = [
            call.args[0]
            for call in mock_sb.table.return_value.insert.call_args_list
            if call.args and isinstance(call.args[0], dict)
        ]
        user_row = next(row for row in inserted_rows if row.get("role") == "user")
        assistant_row = next(
            row for row in inserted_rows if row.get("role") == "assistant"
        )
        user_metadata = user_row["metadata"]
        assert {
            key: user_metadata[key]
            for key in (
                "query_intent",
                "effective_query_intent",
                "answer_contract",
                "standalone_query",
            )
        } == {
            "query_intent": "FACT_QA",
            "effective_query_intent": "FACT_QA",
            "answer_contract": "DIRECT",
            "standalone_query": "บริษัทมีข้อมูลอะไร",
        }
        assert user_metadata["evidence_slot_plan"]["operation"] == "extract"
        assert (
            user_metadata["evidence_slot_plan"]["decomposition_reason"]
            == "simple_scalar"
        )
        assert len(user_metadata["evidence_slot_plan"]["required_slot_ids"]) == 1
        assert assistant_row["metadata"]["answer_strategy"] == "validated_model"

    @patch("app.routers.chat.generate_response", new_callable=AsyncMock)
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_sources_in_response(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate
    ):
        """Response should contain source references with document_id, chunk_index, score, chunk_id."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        query = "บริษัทมีข้อมูลอะไร"
        plan = build_query_plan(query)
        parents = [
            _make_parent_result("p1", "doc-A", 0, "บริษัทมีข้อมูลข้อความ A", 0.95),
            _make_parent_result("p2", "doc-B", 3, "บริษัทมีข้อมูลข้อความ B", 0.80),
        ]
        parents = [_bind_parent_to_plan(parent, plan) for parent in parents]
        # Set scores to show that it returns in response
        parents[0].best_child_similarity = 0.9
        parents[1].best_child_similarity = 0.6

        from app.services.rag_pipeline import RerankedResult
        mock_rag.return_value = RerankedResult(
            parent_chunks=parents,
            surviving_texts=[parent.text for parent in parents],
        )

        mock_generate.return_value = "บริษัทมีข้อมูลข้อความ A [1]"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": query,
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        data = response.json()

        assert len(data["sources"]) == 2
        assert data["sources"][0]["document_id"] == "doc-A"
        assert data["sources"][0]["chunk_index"] == 0
        assert data["sources"][0]["score"] == 0.9
        assert data["sources"][0]["chunk_id"] == "p1"
        assert data["sources"][1]["document_id"] == "doc-B"

    @patch("app.routers.chat.generate_response_stream")
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_stream_buffers_and_validates_citations_before_emitting(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate_stream
    ):
        """Invalid streamed output with no relevant extract fails closed."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
        query = "คำถาม"
        parent = _make_parent_result(text="เนื้อหาจริง")
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        # LLM streams invalid citation [99]
        async def mock_generator(*args, **kwargs):
            yield "คำตอบทดสอบ "
            yield "[99]"
        mock_generate_stream.return_value = mock_generator()

        response = client.post(
            "/api/chat/ask/stream",
            json={
                "user_query": query,
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        # Parse the SSE output lines
        sse_lines = [line for line in response.text.split("\n") if line.strip()]
        
        # Buffered model output is rejected before any token is exposed.
        replace_events = [line for line in sse_lines if 'type": "replace' in line]
        assert replace_events == []
        import json
        token_events = [line for line in sse_lines if 'type": "token' in line]
        assert len(token_events) == 1
        event_data = json.loads(token_events[0].replace("data: ", ""))
        from app.services.grounded_answer import INSUFFICIENT_EVIDENCE_MESSAGE
        assert event_data["content"] == INSUFFICIENT_EVIDENCE_MESSAGE
        assert "[99]" not in response.text
        status_events = [
            json.loads(line.replace("data: ", ""))
            for line in sse_lines
            if 'type": "status' in line
        ]
        assert any(event["stage"] == "generating" for event in status_events)
        assert next(
            index for index, line in enumerate(sse_lines) if 'stage": "generating' in line
        ) < next(
            index for index, line in enumerate(sse_lines) if 'type": "token' in line
        )

        # Clients may close immediately on this event, so it must remain the
        # final application frame in the stream.
        final_event = json.loads(sse_lines[-1].replace("data: ", ""))
        assert final_event == {"type": "done", "answer_outcome": "INSUFFICIENT_EVIDENCE"}

    @patch("app.routers.chat.generate_response_stream")
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_stream_does_not_print_non_ascii_retrieved_text(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate_stream
    ):
        """A Windows CP1252 console must not turn valid Thai retrieval into HTTP 500."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult

        parent = _make_parent_result(text="หมวดที่ 5 การบัญชี รายงาน และการสอบบัญชี")
        mock_rag.return_value = RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
        )

        async def mock_generator(*args, **kwargs):
            yield "คำตอบ [1]"

        mock_generate_stream.return_value = mock_generator()

        def cp1252_print(*args, **kwargs):
            " ".join(str(arg) for arg in args).encode("cp1252")

        with patch("app.routers.chat.print", side_effect=cp1252_print, create=True):
            response = client.post(
                "/api/chat/ask/stream",
                json={
                    "user_query": "เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง",
                    "organization_id": FAKE_ORG_ID,
                    "bot_id": "bot-001-test",
                    "platform_user_id": "user-001-test",
                    "platform_source": "web",
                },
            )

        assert response.status_code == 200
        assert '"type": "done"' in response.text

    @patch("app.routers.chat.generate_response_stream")
    @patch("app.routers.chat.retrieve_and_rerank", new_callable=AsyncMock)
    @patch("app.routers.chat.get_embedding_service")
    @patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
    @patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
    def test_stream_refusal_variant_is_canonical_and_has_no_sources(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate_stream
    ):
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder
        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult

        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
        )

        async def mock_generator(*args, **kwargs):
            yield "ไม่พบข้อมูลที่เกี่ยวข้อง"
            yield "ในเอกสาร [1] [2]"

        mock_generate_stream.return_value = mock_generator()

        response = client.post(
            "/api/chat/ask/stream",
            json={
                "user_query": "เนื้อหา หมวดที่ 5 กล่าวว่ายังไงบ้าง",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        import json

        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        sources_event = next(event for event in events if event["type"] == "sources")
        token_event = next(event for event in events if event["type"] == "token")
        assert sources_event["sources"] == []
        assert token_event["content"] == "ไม่พบข้อมูลในเอกสาร"


@patch("app.routers.chat.generate_response", new_callable=AsyncMock)
@patch("app.routers.chat.plan_and_retrieve", new_callable=AsyncMock)
@patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
@patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
def test_invalid_summary_does_not_fall_back_to_outline(
    mock_verify,
    mock_validate_bot,
    mock_plan_and_retrieve,
    mock_generate,
):
    from app.services.rag_pipeline import RerankedResult
    from app.utils.query_intent import AnswerContract, QueryIntent

    parent = _make_parent_result(text="หมวดที่ 1 บททั่วไป")
    plan = SimpleNamespace(
        standalone_query="สรุปเอกสารนี้",
        intent=QueryIntent.DOCUMENT_SUMMARY,
        effective_intent=QueryIntent.DOCUMENT_SUMMARY,
        answer_contract=AnswerContract.DIRECT,
    )
    mock_plan_and_retrieve.return_value = SimpleNamespace(
        plan=plan,
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[parent.text],
        ),
    )
    mock_validate_bot.return_value = {"id": "bot-001-test", "system_prompt": None}
    mock_generate.return_value = "เอกสารกล่าวถึงบททั่วไป"

    response = client.post(
        "/api/chat/ask",
        json={
            "user_query": "สรุปเอกสารนี้",
            "organization_id": FAKE_ORG_ID,
            "bot_id": "bot-001-test",
            "platform_user_id": "user-001-test",
            "platform_source": "web",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.json()["sources"] == []


@patch("app.routers.chat.generate_response_stream")
@patch("app.routers.chat.plan_and_retrieve", new_callable=AsyncMock)
@patch("app.routers.chat._validate_bot", new_callable=AsyncMock)
@patch("app.routers.chat.verify_organization", new_callable=AsyncMock)
def test_stream_summary_returns_grounded_content_not_outline(
    mock_verify,
    mock_validate_bot,
    mock_plan_and_retrieve,
    mock_generate_stream,
):
    from app.services.rag_pipeline import RerankedResult
    from app.utils.query_intent import QueryIntent

    query = "สรุปเอกสารนี้"
    generated_fact = (
        "ผู้สอบบัญชีมีอำนาจตรวจสอบบัญชี เอกสาร และหลักฐานเกี่ยวกับรายได้ "
        "รายจ่าย ตลอดจนทรัพย์สินและหนี้สินของบริษัทได้"
    )
    parent = _make_parent_result(
        text=(
            f"{generated_fact}\n\n"
            "หมวดที่ 1 บททั่วไป\nหมวดที่ 2 การออกหุ้นและการโอนหุ้น"
        )
    )
    plan = build_query_plan(query)
    assert plan.effective_intent is QueryIntent.DOCUMENT_SUMMARY
    parent = _bind_parent_to_plan(parent, plan, surface=generated_fact)
    mock_plan_and_retrieve.return_value = SimpleNamespace(
        plan=plan,
        rag_result=RerankedResult(
            parent_chunks=[parent],
            surviving_texts=[generated_fact],
        ),
    )
    mock_validate_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

    async def mock_generator(*args, **kwargs):
        yield (
            "สรุปสาระสำคัญ:\n"
            "- ผู้สอบบัญชีมีอำนาจตรวจสอบบัญชี เอกสาร และหลักฐานเกี่ยวกับรายได้ "
            "รายจ่าย ตลอดจนทรัพย์สินและหนี้สินของบริษัทได้ [1]"
        )

    mock_generate_stream.return_value = mock_generator()

    response = client.post(
        "/api/chat/ask/stream",
        json={
                "user_query": "สรุปเอกสารนี้",
            "organization_id": FAKE_ORG_ID,
            "bot_id": "bot-001-test",
            "platform_user_id": "user-001-test",
            "platform_source": "web",
        },
    )

    assert response.status_code == 200
    import json

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    token_event = next(event for event in events if event["type"] == "token")
    assert token_event["content"] == f"- {generated_fact} [1]"
    assert "หมวดที่ 1 บททั่วไป" not in token_event["content"]
