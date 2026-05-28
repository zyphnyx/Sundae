"""
SUNDAE Backend — Shared RAG Pipeline Helper

Provides a unified retrieve-and-rerank function used by all channels
(Web Chat, Widget, LINE) to ensure consistent reranking behavior.

This module was created as part of the P0 strict-grounding patch to
eliminate inconsistent reranker usage across channels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from app.services.ai_models import get_reranker_service
from app.services.vector_search import RetrievedParentChunk, search_parent_chunks

logger = logging.getLogger(__name__)


@dataclass
class RerankedResult:
    """Result of the retrieve-and-rerank pipeline."""

    parent_chunks: List[RetrievedParentChunk]
    surviving_texts: List[str]


async def retrieve_and_rerank(
    query_text: str,
    query_embedding: List[float],
    organization_id: str,
    bot_id: str,
    *,
    retrieval_top_k: int = 10,
    rerank_top_k: int = 5,
) -> RerankedResult:
    """Shared retrieval + rerank logic for all channels.

    Steps:
      1. Vector search for parent chunks (top_k=retrieval_top_k)
      2. If >= 2 candidates, rerank with bge-reranker-v2-m3
      3. If only 1 candidate, use it directly (no rerank needed)

    Args:
        query_text:       The user's question text (for reranker scoring).
        query_embedding:  The query vector (1024-dim for bge-m3).
        organization_id:  Tenant ID — required for data isolation.
        bot_id:           Bot ID — filters to that bot's documents.
        retrieval_top_k:  Number of parent chunks to retrieve before rerank.
        rerank_top_k:     Number of chunks to keep after rerank.

    Returns:
        RerankedResult with parent_chunks and surviving_texts.
    """
    parent_results = await search_parent_chunks(
        query_embedding=query_embedding,
        organization_id=organization_id,
        bot_id=bot_id,
        top_k=retrieval_top_k,
    )

    if not parent_results:
        logger.info(
            "No parent chunks found (org=%s, bot=%s)",
            organization_id, bot_id,
        )
        return RerankedResult(parent_chunks=[], surviving_texts=[])

    if len(parent_results) >= 2:
        reranker = get_reranker_service()
        rerank_results = await reranker.rerank(
            query=query_text,
            passages=[p.text for p in parent_results],
            top_k=rerank_top_k,
        )

        # Map reranked results back to parent chunk objects
        reranked_parents = []
        surviving_texts = []
        for rr in rerank_results:
            if rr.original_index < len(parent_results):
                parent = parent_results[rr.original_index]
                # Update the similarity score to reflect reranker score
                reranked_parents.append(parent)
                surviving_texts.append(rr.text)

        logger.info(
            "Reranked %d → %d parent chunks (org=%s, bot=%s)",
            len(parent_results),
            len(reranked_parents),
            organization_id,
            bot_id,
        )
        return RerankedResult(
            parent_chunks=reranked_parents,
            surviving_texts=surviving_texts,
        )
    else:
        # Only 1 candidate — use directly without reranking
        logger.info(
            "Single parent chunk — skipping rerank (org=%s, bot=%s)",
            organization_id, bot_id,
        )
        return RerankedResult(
            parent_chunks=parent_results,
            surviving_texts=[p.text for p in parent_results],
        )
