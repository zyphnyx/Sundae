"""
Unit tests for the AI Models service (Embedding & Reranker).

Uses mocked SentenceTransformer and CrossEncoder to avoid downloading
real models during CI/testing.
"""

from __future__ import annotations

import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from app.services.ai_models import (
    EmbeddingService,
    RerankerService,
    RerankResult,
    get_embedding_service,
    get_reranker_service,
    reset_services,
)


# ═══════════════════════════════════════════════════════════════════
# Fixtures & Helpers
# ═══════════════════════════════════════════════════════════════════

EMBED_DIM = 1024


def _fake_embeddings(n: int) -> np.ndarray:
    """Generate n random normalised 1024-dim embedding vectors."""
    rng = np.random.default_rng(42)
    vecs = rng.random((n, EMBED_DIM), dtype=np.float32)
    # Normalise to unit vectors (mimics normalize_embeddings=True)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


@pytest.fixture(autouse=True)
def _reset_singletons():
    """Reset singleton instances before each test."""
    reset_services()
    yield
    reset_services()


# ═══════════════════════════════════════════════════════════════════
# Tests for EmbeddingService
# ═══════════════════════════════════════════════════════════════════


class TestEmbeddingService:
    """Tests for the embedding pipeline."""

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_texts_returns_correct_shape(self, mock_st_cls):
        """embed_texts_sync should return N vectors of 1024 dims."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(3)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        results = service.embed_texts_sync(["text1", "text2", "text3"])

        assert len(results) == 3
        assert all(len(vec) == EMBED_DIM for vec in results)
        assert all(isinstance(vec, list) for vec in results)

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_texts_returns_plain_python_floats(self, mock_st_cls):
        """Vectors must be plain Python lists (not numpy) for JSON."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(1)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        results = service.embed_texts_sync(["hello"])

        assert isinstance(results[0], list)
        assert isinstance(results[0][0], float)

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_texts_calls_normalize(self, mock_st_cls):
        """Model.encode should be called with normalize_embeddings=True."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(1)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        service.embed_texts_sync(["hello"])

        mock_model.encode.assert_called_once()
        call_kwargs = mock_model.encode.call_args
        assert call_kwargs.kwargs.get("normalize_embeddings") is True

    def test_embed_empty_list_raises(self):
        """Should raise ValueError for empty input."""
        service = EmbeddingService(model_name="test-model")
        with pytest.raises(ValueError, match="empty"):
            service.embed_texts_sync([])

    @patch("sentence_transformers.SentenceTransformer")
    def test_model_loaded_only_once(self, mock_st_cls):
        """Model should load lazily on first use and be cached."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(1)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        service.embed_texts_sync(["a"])
        service.embed_texts_sync(["b"])
        service.embed_texts_sync(["c"])

        # SentenceTransformer() should have been called exactly once
        assert mock_st_cls.call_count == 1

    @pytest.mark.asyncio
    @patch("sentence_transformers.SentenceTransformer")
    async def test_embed_texts_async(self, mock_st_cls):
        """Async wrapper should produce the same results."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(2)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        results = await service.embed_texts(["hello", "world"])

        assert len(results) == 2
        assert all(len(v) == EMBED_DIM for v in results)

    @pytest.mark.asyncio
    @patch("sentence_transformers.SentenceTransformer")
    async def test_embed_query(self, mock_st_cls):
        """embed_query should return a single vector."""
        mock_model = MagicMock()
        mock_model.encode.return_value = _fake_embeddings(1)
        mock_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
        mock_model.device = "cpu"
        mock_st_cls.return_value = mock_model

        service = EmbeddingService(model_name="test-model")
        vec = await service.embed_query("คำถามภาษาไทย")

        assert isinstance(vec, list)
        assert len(vec) == EMBED_DIM


# ═══════════════════════════════════════════════════════════════════
# Tests for RerankerService
# ═══════════════════════════════════════════════════════════════════


class TestRerankerService:
    """Tests for the reranking pipeline."""

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_returns_sorted_results(self, mock_ce_cls):
        """Results should be sorted by score descending."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.2, 0.9, 0.6])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test-reranker", score_threshold=0.0)
        results = service.rerank_sync(
            "query", ["low", "high", "mid"]
        )

        assert len(results) == 3
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.6)
        assert results[2].score == pytest.approx(0.2)

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_filters_below_threshold(self, mock_ce_cls):
        """Passages below the threshold should be filtered out."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.1, 0.8, 0.25])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test-reranker", score_threshold=0.3)
        results = service.rerank_sync(
            "query", ["bad", "great", "borderline"]
        )

        # Only "great" (0.8) should survive; 0.1 and 0.25 are below 0.3
        assert len(results) == 1
        assert results[0].text == "great"
        assert results[0].score == pytest.approx(0.8)

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_preserves_original_index(self, mock_ce_cls):
        """Each result should track its original position in the input."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.5, 0.9, 0.7])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test-reranker", score_threshold=0.0)
        results = service.rerank_sync("q", ["a", "b", "c"])

        # "b" was at index 1 in input, should be first in output
        assert results[0].original_index == 1
        assert results[1].original_index == 2
        assert results[2].original_index == 0

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_top_k(self, mock_ce_cls):
        """top_k should limit the number of results."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.5, 0.9, 0.7, 0.8])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test-reranker", score_threshold=0.0)
        results = service.rerank_sync("q", ["a", "b", "c", "d"], top_k=2)

        assert len(results) == 2
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.8)

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_override_threshold(self, mock_ce_cls):
        """Per-call threshold override should work."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.4, 0.6])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test", score_threshold=0.5)

        # With default threshold (0.5): only 0.6 passes
        result_default = service.rerank_sync("q", ["a", "b"])
        assert len(result_default) == 1

        # Override threshold to 0.3: both pass
        result_override = service.rerank_sync(
            "q", ["a", "b"], score_threshold=0.3
        )
        assert len(result_override) == 2

    def test_rerank_empty_query(self):
        """Empty query should return empty list."""
        service = RerankerService(model_name="test")
        assert service.rerank_sync("", ["passage"]) == []

    def test_rerank_empty_passages(self):
        """Empty passages should return empty list."""
        service = RerankerService(model_name="test")
        assert service.rerank_sync("query", []) == []

    @patch("sentence_transformers.CrossEncoder")
    def test_model_loaded_only_once(self, mock_ce_cls):
        """CrossEncoder should load lazily and be cached."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.5])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test", score_threshold=0.0)
        service.rerank_sync("q", ["a"])
        service.rerank_sync("q", ["b"])

        assert mock_ce_cls.call_count == 1

    @pytest.mark.asyncio
    @patch("sentence_transformers.CrossEncoder")
    async def test_rerank_async(self, mock_ce_cls):
        """Async wrapper should produce identical results."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.3, 0.9])
        mock_ce_cls.return_value = mock_model

        service = RerankerService(model_name="test", score_threshold=0.0)
        results = await service.rerank("query", ["a", "b"])

        assert len(results) == 2
        assert results[0].score == pytest.approx(0.9)


# ═══════════════════════════════════════════════════════════════════
# Tests for singleton accessors
# ═══════════════════════════════════════════════════════════════════


class TestSingletons:
    """Tests for get_embedding_service / get_reranker_service."""

    def test_embedding_singleton_same_instance(self):
        s1 = get_embedding_service(model_name="model-a")
        s2 = get_embedding_service(model_name="model-b")  # ignored
        assert s1 is s2

    def test_reranker_singleton_same_instance(self):
        s1 = get_reranker_service(model_name="model-a")
        s2 = get_reranker_service(model_name="model-b")  # ignored
        assert s1 is s2

    def test_reset_creates_new_instances(self):
        s1 = get_embedding_service(model_name="model-a")
        reset_services()
        s2 = get_embedding_service(model_name="model-b")
        assert s1 is not s2


@pytest.mark.asyncio
@patch("sentence_transformers.CrossEncoder")
@patch("sentence_transformers.SentenceTransformer")
async def test_persistent_worker_loads_each_mock_model_once_and_records_inference(embed_cls, rerank_cls):
    from evaluation.generate_answers_real40 import _LatencyRecorder
    embed_model = MagicMock()
    embed_model.device = "cpu"
    embed_model.encode.return_value = _fake_embeddings(1)
    embed_model.get_sentence_embedding_dimension.return_value = EMBED_DIM
    embed_cls.return_value = embed_model
    rerank_model = MagicMock()
    rerank_model.device = "cpu"
    rerank_model.tokenizer.side_effect = lambda pairs, **_: {"input_ids": [[0] for _ in pairs]}
    rerank_model.predict.return_value = np.array([0.9])
    rerank_cls.return_value = rerank_model
    embedding = get_embedding_service(model_name="synthetic-embedding")
    reranker = get_reranker_service(model_name="synthetic-reranker", score_threshold=0.0)
    events = []
    with _LatencyRecorder() as recorder:
        for query in ("synthetic station", "สถานีตัวอย่าง"):
            recorder.begin_case()
            assert len(await embedding.embed_query(query)) == EMBED_DIM
            assert len(await reranker.rerank(query, ["synthetic evidence"])) == 1
            events.extend(recorder.finish_case()["events"])
    assert embed_cls.call_count == rerank_cls.call_count == 1
    for kind in ("embedding", "reranker"):
        loads = [e for e in events if e["name"] == f"{kind}.model_load"]
        assert [e["cache"] for e in loads] == ["miss", "hit"]
        assert len([e for e in events if e["name"] == f"{kind}.inference"]) == 2


@pytest.mark.asyncio
@patch("sentence_transformers.CrossEncoder")
async def test_pilot_out_of_memory_cannot_be_swallowed_as_reranker_fallback(rerank_cls):
    from evaluation.generate_answers_real40 import _LatencyRecorder, PilotOutOfMemory
    model = MagicMock()
    model.predict.side_effect = MemoryError("synthetic out of memory")
    rerank_cls.return_value = model
    service = get_reranker_service(model_name="synthetic-reranker")
    with _LatencyRecorder() as recorder:
        recorder.begin_case()
        with pytest.raises(PilotOutOfMemory):
            await service.rerank("synthetic query", ["synthetic evidence"])
        events = recorder.finish_case()["events"]
    assert any(e["name"] == "reranker.inference" and e["status"] == "failed" for e in events)


@pytest.mark.parametrize("query,prefix", [
    ("When are garden tools inspected?", "Garden maintenance record"),
    ("ตรวจเครื่องมือของโรงฝึกงานเมื่อใด", "รายการตรวจเครื่องมือโรงฝึกงาน"),
])
def test_cpu_length_batches_preserve_all_candidates_scores_and_stable_ranking(query, prefix):
    """Synthetic inputs outside evaluation data: retain duplicates and late indices."""
    passages = [prefix + (" detail" * ((i * 7) % 11)) for i in range(19)]
    # Identical passages must remain distinct candidates, not be deduplicated.
    passages[17] = passages[2]
    expected_pairs = [[query, text] for text in passages]
    score_by_text = {text: (len(text) % 3) / 4 + 0.25 for text in passages}
    model = MagicMock()
    model.device = "cpu"
    model.tokenizer.side_effect = lambda pairs, **_: {"input_ids": [[0] * len(p[1]) for p in pairs]}
    model.predict.side_effect = lambda pairs, **_: np.array([score_by_text[p[1]] for p in pairs])
    service = RerankerService(score_threshold=0.0)
    service._model = model

    ranked = service.rerank_sync(query, passages)
    order = sorted(range(len(passages)), key=lambda i: (len(passages[i]), i))
    model.predict.assert_called_once_with([expected_pairs[i] for i in order], batch_size=8, show_progress_bar=False)
    model.tokenizer.assert_called_once_with(expected_pairs, padding=False, truncation=True)
    expected_order = sorted(range(len(passages)), key=lambda i: -score_by_text[passages[i]])
    assert [r.original_index for r in ranked] == expected_order
    assert sorted(r.original_index for r in ranked) == list(range(19))
    assert all(r.text == passages[r.original_index] and r.score == score_by_text[r.text] for r in ranked)
    # Threshold and top-k apply after restoring original indices, preserving ties.
    limited = service.rerank_sync(query, passages, top_k=4, score_threshold=0.5)
    assert [r.original_index for r in limited] == [i for i in expected_order if score_by_text[passages[i]] >= 0.5][:4]


def test_cpu_length_batching_keeps_each_document_revision_call_independent():
    model = MagicMock()
    model.device = "cpu"
    model.tokenizer.side_effect = lambda pairs, **_: {"input_ids": [[0] * len(p[1]) for p in pairs]}
    model.predict.side_effect = lambda pairs, **_: np.array([0.75] * len(pairs))
    service = RerankerService(score_threshold=0.0)
    service._model = model
    scopes = [["Orchard document revision one: shared notice", "Orchard document revision one: short"],
              ["Workshop document revision two: shared notice", "Workshop document revision two: short"]]
    for passages in scopes:
        result = service.rerank_sync("maintenance schedule", passages)
        assert [(r.original_index, r.text) for r in result] == list(enumerate(passages))
    assert model.predict.call_count == 2
    for call, passages in zip(model.predict.call_args_list, scopes):
        assert sorted(p[1] for p in call.args[0]) == sorted(passages)
        assert all(p[0] == "maintenance schedule" for p in call.args[0])


@pytest.mark.parametrize("bad_stage", ["tokenizer", "scores"])
def test_cpu_length_batching_fails_closed_on_missing_candidates(bad_stage):
    model = MagicMock()
    model.device = "cpu"
    model.tokenizer.return_value = {"input_ids": [[1]] if bad_stage == "tokenizer" else [[1], [1, 2]]}
    model.predict.return_value = np.array([0.75])
    service = RerankerService()
    service._model = model
    with pytest.raises(RuntimeError, match="count mismatch"):
        service.rerank_sync("synthetic inspection", ["short note", "longer inspection note"])
    if bad_stage == "tokenizer":
        model.predict.assert_not_called()
