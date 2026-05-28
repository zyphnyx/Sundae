"""
Unit tests for the RAG Chat Router (Task 6.6.2).

Uses mocked services to test the full RAG pipeline without
requiring a live database, GPU, or Ollama instance.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.ai_models import RerankResult
from app.services.vector_search import RetrievedParentChunk
from app.core.auth import require_approved, CurrentUser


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
        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        mock_generate.return_value = "คำตอบจากเอกสารครับ"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "ข้อมูลเกี่ยวกับบริษัท",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        data = response.json()
        # Fallback citation [1] is injected because mock LLM output has no citation markers
        assert data["answer"] == "คำตอบจากเอกสารครับ [1]"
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
        parent = _make_parent_result()
        mock_rag.return_value = RerankedResult(parent_chunks=[parent], surviving_texts=[parent.text])

        mock_generate.return_value = "คำตอบทดสอบ"

        mock_sb = _mock_supabase_for_chat()
        mock_get_sb.return_value = mock_sb

        # Also mock verify_session_access
        with patch("app.routers.chat.verify_session_access", new_callable=AsyncMock):
            response = client.post(
                "/api/chat/ask",
                json={
                    "user_query": "คำถาม",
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

        parents = [
            _make_parent_result("p1", "doc-A", 0, "ข้อความ A", 0.95),
            _make_parent_result("p2", "doc-B", 3, "ข้อความ B", 0.80),
        ]
        # Set scores to show that it returns in response
        parents[0].best_child_similarity = 0.9
        parents[1].best_child_similarity = 0.6

        from app.services.rag_pipeline import RerankedResult
        mock_rag.return_value = RerankedResult(parent_chunks=parents, surviving_texts=["ข้อความ A", "ข้อความ B"])

        mock_generate.return_value = "คำตอบรวม"

        response = client.post(
            "/api/chat/ask",
            json={
                "user_query": "คำถาม",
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
    def test_stream_citation_replacement(
        self, mock_verify, mock_val_bot, mock_get_emb, mock_rag, mock_generate_stream
    ):
        """Streaming chat post-processing yields 'replace' SSE event if LLM streamed invalid citations."""
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=FAKE_EMBEDDING)
        mock_get_emb.return_value = mock_embedder

        mock_val_bot.return_value = {"id": "bot-001-test", "system_prompt": None}

        from app.services.rag_pipeline import RerankedResult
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
                "user_query": "คำถาม",
                "organization_id": FAKE_ORG_ID,
                "bot_id": "bot-001-test",
                "platform_user_id": "user-001-test",
                "platform_source": "web",
            },
        )

        assert response.status_code == 200
        # Parse the SSE output lines
        sse_lines = [line for line in response.text.split("\n") if line.strip()]
        
        # We expect a replace event somewhere because [99] is out of range for 1 source
        # Expected cleaned output replaces [99] with fallback [1]
        replace_events = [line for line in sse_lines if 'type": "replace' in line]
        assert len(replace_events) == 1
        import json
        event_data = json.loads(replace_events[0].replace("data: ", ""))
        assert event_data["content"] == "คำตอบทดสอบ [1]"
