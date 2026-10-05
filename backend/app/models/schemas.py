"""
Pydantic schemas for request / response models.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ── Health ───────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str


# ── Vector Search ────────────────────────────────────────────────


class VectorSearchRequest(BaseModel):
    """Request body for the vector search endpoint."""

    query_embedding: List[float] = Field(
        ...,
        description="Query vector (1024-dim for bge-m3)",
        min_length=1,
    )
    organization_id: str = Field(
        ...,
        description="Tenant ID — mandatory for data isolation",
    )
    top_k: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of child chunks to retrieve",
    )


class MatchedChildChunkResponse(BaseModel):
    """A child chunk returned from vector search."""

    id: str
    parent_id: str
    document_id: str
    chunk_index: int
    text: str
    similarity: float


class RetrievedParentChunkResponse(BaseModel):
    """A parent chunk with retrieval metadata."""

    id: str
    document_id: str
    chunk_index: int
    text: str
    best_child_similarity: float
    matched_children: List[MatchedChildChunkResponse]


class VectorSearchResponse(BaseModel):
    """Response body for the vector search endpoint."""

    organization_id: str
    parent_chunks: List[RetrievedParentChunkResponse]
    total_parents: int
    total_children_matched: int
