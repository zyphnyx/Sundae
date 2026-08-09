"""
Vector Search Service — Parent-Child Retrieval Pipeline

Implements the core retrieval logic for the SUNDAE RAG pipeline:
  1. Vector search on ``document_child_chunks`` via Supabase RPC
  2. Deduplicate → extract unique ``parent_id``s
  3. Fetch full parent chunk text from ``document_parent_chunks``
  4. Return structured results ready for reranking

SECURITY:
    Every function requires ``organization_id`` as a mandatory parameter.
    This is the primary multi-tenant isolation mechanism since the backend
    uses the Supabase Service Role Key (which bypasses RLS).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from supabase import AsyncClient

from app.core.config import get_settings
from app.core.database import get_supabase

logger = logging.getLogger(__name__)


# ── Data structures ──────────────────────────────────────────────


@dataclass
class MatchedChildChunk:
    """A child chunk returned from the vector similarity search."""

    id: str
    parent_id: str
    document_id: str
    document_name: Optional[str] = None
    chunk_index: int = 0
    text: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    similarity: float = 0.0
    vector_similarity: float = 0.0
    lexical_score: float = 0.0
    hybrid_score: float = 0.0
    retrieval_source: str = "dense"


@dataclass
class RetrievedParentChunk:
    """A parent chunk with its retrieval metadata."""

    id: str
    document_id: str
    document_name: Optional[str] = None
    chunk_index: int = 0
    text: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    # The best similarity score among the child chunks that mapped to this parent
    best_child_similarity: float = 0.0
    best_vector_similarity: float = 0.0
    best_lexical_score: float = 0.0
    best_hybrid_score: float = 0.0
    reranker_score: Optional[float] = None
    retrieval_source: str = "dense"
    # All child chunks that pointed to this parent
    matched_children: List[MatchedChildChunk] = field(default_factory=list)


def _parse_child_row(row: dict) -> MatchedChildChunk:
    """Parse an RPC row into a MatchedChildChunk."""
    similarity = float(row.get("similarity", 0.0) or 0.0)
    vector_similarity = float(row.get("vector_similarity", similarity) or 0.0)
    lexical_score = float(row.get("lexical_score", 0.0) or 0.0)
    hybrid_score = float(row.get("hybrid_score", similarity) or similarity)

    return MatchedChildChunk(
        id=row["id"],
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        document_name=row.get("document_name"),
        chunk_index=row["chunk_index"],
        text=row["text"],
        page_start=row.get("page_start"),
        page_end=row.get("page_end"),
        similarity=similarity,
        vector_similarity=vector_similarity,
        lexical_score=lexical_score,
        hybrid_score=hybrid_score,
        retrieval_source=row.get("retrieval_source") or "dense",
    )


# ── Vector search pipeline ───────────────────────────────────────


async def search_child_chunks(
    query_embedding: List[float],
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[MatchedChildChunk]:
    """Execute vector similarity search on child chunks.

    Calls the ``match_child_chunks`` PostgreSQL RPC function which:
    - Uses the HNSW index for fast approximate cosine search
    - Filters by ``organization_id`` (mandatory)
    - Optionally filters by ``bot_id`` (only returns chunks from that bot's documents)
    - Returns the top-K most similar child chunks

    Args:
        query_embedding:  The query vector (1024 dimensions for bge-m3).
        organization_id:  Tenant ID — **required** for data isolation.
        bot_id:           Optional bot ID — filters to only that bot's documents.
        top_k:            Number of results to return (default 20).
        supabase:         Optional client override (for testing).

    Returns:
        List of ``MatchedChildChunk`` sorted by similarity (descending).
    """
    client = supabase or get_supabase()

    rpc_params: dict = {
        "query_embedding": query_embedding,
        "target_org_id": organization_id,
        "match_count": top_k,
    }
    if bot_id:
        rpc_params["target_bot_id"] = bot_id

    try:
        query = client.rpc("match_child_chunks", rpc_params)
        response = await query.execute()
    except Exception as exc:
        logger.error("Vector search RPC failed (org=%s): %s", organization_id, exc)
        raise RuntimeError(f"Vector search failed: {exc}") from exc

    if not response.data:
        logger.info(
            "Vector search returned 0 results for org=%s", organization_id
        )
        return []

    return [_parse_child_row(row) for row in response.data]


async def search_child_chunks_hybrid(
    query_embedding: List[float],
    query_text: str,
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[MatchedChildChunk]:
    """Execute hybrid child chunk search using vector + lexical candidates."""
    client = supabase or get_supabase()

    rpc_params: dict = {
        "query_embedding": query_embedding,
        "query_text": query_text,
        "target_org_id": organization_id,
        "match_count": top_k,
    }
    if bot_id:
        rpc_params["target_bot_id"] = bot_id

    try:
        query = client.rpc("match_child_chunks_hybrid", rpc_params)
        response = await query.execute()
    except Exception as exc:
        logger.error("Hybrid search RPC failed (org=%s): %s", organization_id, exc)
        raise RuntimeError(f"Hybrid search failed: {exc}") from exc

    if not response.data:
        logger.info("Hybrid search returned 0 results for org=%s", organization_id)
        return []

    return [_parse_child_row(row) for row in response.data]


async def fetch_parent_chunks(
    parent_ids: List[str],
    organization_id: str,
    *,
    supabase: Optional[AsyncClient] = None,
) -> dict[str, dict]:
    """Fetch full parent chunk records by ID, filtered by organization.

    Args:
        parent_ids:       List of parent chunk UUIDs to fetch.
        organization_id:  Tenant ID — **required** for data isolation.
        supabase:         Optional client override (for testing).

    Returns:
        Dict mapping ``parent_id → row dict``.
    """
    if not parent_ids:
        return {}

    client = supabase or get_supabase()

    # CRITICAL: Even though we filter by parent_ids, we ALSO filter by
    # organization_id to prevent any possibility of cross-tenant access
    # (e.g. if a child chunk's parent_id was somehow corrupted).
    query = (
        client.table("document_parent_chunks")
        .select("id, document_id, chunk_index, text, page_start, page_end")
        .in_("id", parent_ids)
        .eq("organization_id", organization_id)
    )
    response = await query.execute()

    return {row["id"]: row for row in (response.data or [])}


async def fetch_document_overview_chunks(
    organization_id: str,
    bot_id: str,
    *,
    max_chunks: int | None = None,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Fetch linked-document parents for page-coverage overview questions.

    Whole-document questions are not relevance searches: the opening and
    closing pages can be essential even when their embedding is not similar to
    the word "overview". This path remains tenant- and bot-scoped by resolving
    only ready documents whose ``bot_ids`` contain the requested bot.
    """

    client = supabase or get_supabase()
    documents_response = await (
        client.table("documents")
        .select("id, name")
        .eq("organization_id", organization_id)
        .contains("bot_ids", [bot_id])
        .eq("status", "ready")
    ).execute()
    documents = documents_response.data or []
    if not documents:
        return []

    document_names = {row["id"]: row.get("name") for row in documents}
    if max_chunks is not None and max_chunks <= 0:
        return []

    # PostgREST commonly caps one response at 1,000 rows. Page explicitly so
    # an overview of a long document does not sample only its first 500
    # chunks and silently lose the closing pages before coverage selection.
    page_size = 500
    parent_rows: list[dict] = []
    offset = 0
    while max_chunks is None or len(parent_rows) < max_chunks:
        remaining = (
            page_size
            if max_chunks is None
            else min(page_size, max_chunks - len(parent_rows))
        )
        parent_response = await (
            client.table("document_parent_chunks")
            .select("id, document_id, chunk_index, text, page_start, page_end")
            .eq("organization_id", organization_id)
            .in_("document_id", list(document_names))
            .order("document_id")
            .order("page_start")
            .order("chunk_index")
            .range(offset, offset + remaining - 1)
        ).execute()
        batch = parent_response.data or []
        parent_rows.extend(batch)
        if len(batch) < remaining:
            break
        offset += remaining

    return [
        RetrievedParentChunk(
            id=row["id"],
            document_id=row["document_id"],
            document_name=document_names.get(row["document_id"]),
            chunk_index=row["chunk_index"],
            text=row["text"],
            page_start=row.get("page_start"),
            page_end=row.get("page_end"),
            retrieval_source="document_coverage",
        )
        for row in parent_rows
    ]


async def fetch_adjacent_parent_chunks(
    anchor_chunks: List[RetrievedParentChunk],
    organization_id: str,
    *,
    chunks_before: int = 0,
    chunks_after: int = 6,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Fetch same-document context surrounding trusted anchor chunks.

    This helper deliberately accepts only already-retrieved anchors and keeps
    every database lookup scoped to their document and organization.  It is
    used by structured section lookups *after* the exact-locator evidence gate
    succeeds, so neighbouring chunks can complete a section without weakening
    the zero-hallucination gate.
    """

    if not anchor_chunks:
        return []

    client = supabase or get_supabase()
    before = max(0, int(chunks_before))
    after = max(0, int(chunks_after))
    rows_by_id: dict[str, RetrievedParentChunk] = {}
    document_order: dict[str, int] = {}

    for anchor in anchor_chunks:
        document_order.setdefault(anchor.document_id, len(document_order))
        start_index = max(0, anchor.chunk_index - before)
        end_index = anchor.chunk_index + after
        response = await (
            client.table("document_parent_chunks")
            .select("id, document_id, chunk_index, text, page_start, page_end")
            .eq("organization_id", organization_id)
            .eq("document_id", anchor.document_id)
            .gte("chunk_index", start_index)
            .lte("chunk_index", end_index)
            .order("chunk_index")
        ).execute()

        for row in response.data or []:
            row_id = row["id"]
            if row_id in rows_by_id:
                continue
            is_anchor = row_id == anchor.id
            rows_by_id[row_id] = RetrievedParentChunk(
                id=row_id,
                document_id=row["document_id"],
                document_name=anchor.document_name,
                chunk_index=row["chunk_index"],
                text=row["text"],
                page_start=row.get("page_start"),
                page_end=row.get("page_end"),
                best_child_similarity=(
                    anchor.best_child_similarity if is_anchor else 0.0
                ),
                best_vector_similarity=(
                    anchor.best_vector_similarity if is_anchor else 0.0
                ),
                best_lexical_score=(
                    anchor.best_lexical_score if is_anchor else 0.0
                ),
                best_hybrid_score=(
                    anchor.best_hybrid_score if is_anchor else 0.0
                ),
                reranker_score=anchor.reranker_score if is_anchor else None,
                retrieval_source=(
                    anchor.retrieval_source if is_anchor else "section_adjacent"
                ),
                matched_children=anchor.matched_children if is_anchor else [],
            )

    # A mocked or eventually-consistent store may omit the anchor row from the
    # range response. Preserve the trusted anchor rather than dropping it.
    for anchor in anchor_chunks:
        rows_by_id.setdefault(anchor.id, anchor)

    return sorted(
        rows_by_id.values(),
        key=lambda parent: (
            document_order.get(parent.document_id, len(document_order)),
            parent.chunk_index,
        ),
    )


async def search_parent_chunks(
    query_embedding: List[float],
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Full Parent-Child retrieval pipeline.

    1. Vector search on child chunks → Top-K children (filtered by bot_id)
    2. Extract unique parent_ids from matched children
    3. Fetch full parent chunk text (with org_id filter)
    4. Aggregate children under their parents, keep best similarity score

    Args:
        query_embedding:  The query vector (1024-dim).
        organization_id:  Tenant ID — **required** for data isolation.
        bot_id:           Optional bot ID — only search that bot's documents.
        top_k:            Number of child chunks to retrieve (default 20).
        supabase:         Optional client override (for testing).

    Returns:
        List of ``RetrievedParentChunk`` sorted by best_child_similarity
        (descending). Ready for reranking.
    """
    matched_children = await search_child_chunks(
        query_embedding=query_embedding,
        organization_id=organization_id,
        bot_id=bot_id,
        top_k=top_k,
        supabase=supabase,
    )

    return await _parents_from_matched_children(
        matched_children=matched_children,
        organization_id=organization_id,
        supabase=supabase,
    )


async def search_parent_chunks_hybrid(
    query_embedding: List[float],
    query_text: str,
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Full hybrid retrieval pipeline.

    Merges dense and lexical child candidates, maps them to parent chunks,
    and returns parent chunks sorted by best hybrid score.
    """
    matched_children = await search_child_chunks_hybrid(
        query_embedding=query_embedding,
        query_text=query_text,
        organization_id=organization_id,
        bot_id=bot_id,
        top_k=top_k,
        supabase=supabase,
    )

    return await _parents_from_matched_children(
        matched_children=matched_children,
        organization_id=organization_id,
        supabase=supabase,
    )


async def _parents_from_matched_children(
    *,
    matched_children: List[MatchedChildChunk],
    organization_id: str,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Map matched child chunks to parent chunks and aggregate scores."""

    if not matched_children:
        return []

    # Step 2 — Extract unique parent_ids
    parent_ids = list({child.parent_id for child in matched_children})

    logger.info(
        "Matched %d children → %d unique parents (org=%s)",
        len(matched_children),
        len(parent_ids),
        organization_id,
    )

    # Step 3 — Fetch parent chunk full text
    parent_map = await fetch_parent_chunks(
        parent_ids=parent_ids,
        organization_id=organization_id,
        supabase=supabase,
    )

    # Step 4 — Aggregate: group children under their parents
    parent_children: dict[str, List[MatchedChildChunk]] = {}
    for child in matched_children:
        parent_children.setdefault(child.parent_id, []).append(child)

    results: List[RetrievedParentChunk] = []
    for parent_id, children in parent_children.items():
        parent_row = parent_map.get(parent_id)
        if parent_row is None:
            # Parent not found or belongs to a different org — skip silently
            logger.warning(
                "Parent chunk %s not found for org=%s — skipping",
                parent_id,
                organization_id,
            )
            continue

        best_score = max(c.similarity for c in children)
        best_vector = max(c.vector_similarity for c in children)
        best_lexical = max(c.lexical_score for c in children)
        best_hybrid = max(c.hybrid_score for c in children)
        sources = {c.retrieval_source for c in children}
        if "hybrid" in sources or ("dense" in sources and "lexical" in sources):
            retrieval_source = "hybrid"
        elif "lexical" in sources:
            retrieval_source = "lexical"
        else:
            retrieval_source = "dense"
        doc_name = children[0].document_name if children else None
        results.append(
            RetrievedParentChunk(
                id=parent_row["id"],
                document_id=parent_row["document_id"],
                document_name=doc_name,
                chunk_index=parent_row["chunk_index"],
                text=parent_row["text"],
                page_start=parent_row.get("page_start"),
                page_end=parent_row.get("page_end"),
                best_child_similarity=best_score,
                best_vector_similarity=best_vector,
                best_lexical_score=best_lexical,
                best_hybrid_score=best_hybrid,
                retrieval_source=retrieval_source,
                matched_children=sorted(
                    children, key=lambda c: c.similarity, reverse=True
                ),
            )
        )

    # Sort by best child similarity (descending)
    results.sort(key=lambda r: r.best_child_similarity, reverse=True)

    return results


# ── Chunk storage ────────────────────────────────────────────────


async def store_parent_chunks(
    parent_chunks: list[dict],
    organization_id: str,
    ingestion_run_id: str,
    *,
    supabase: Optional[AsyncClient] = None,
) -> None:
    """Insert parent chunks into ``document_parent_chunks``.

    Args:
        parent_chunks:    List of dicts with keys: id, document_id, chunk_index, text.
        organization_id:  Tenant ID — **required**.
        supabase:         Optional client override (for testing).
    """
    if not parent_chunks:
        return

    client = supabase or get_supabase()

    rows = [
        {
            "id": chunk["id"],
            "document_id": chunk["document_id"],
            "organization_id": organization_id,
            "ingestion_run_id": ingestion_run_id,
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
        }
        for chunk in parent_chunks
    ]

    # Batch insert to avoid payload limits on large documents
    BATCH_SIZE = get_settings().parent_chunk_batch_size
    try:
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            query = client.table("document_parent_chunks").insert(batch)
            await query.execute()
    except Exception as exc:
        logger.error("Failed to store %d parent chunks (org=%s): %s", len(rows), organization_id, exc)
        raise RuntimeError(f"Failed to store parent chunks: {exc}") from exc
    logger.info("Inserted %d parent chunks (org=%s)", len(rows), organization_id)


async def store_child_chunks(
    child_chunks: list[dict],
    organization_id: str,
    ingestion_run_id: str,
    *,
    supabase: Optional[AsyncClient] = None,
) -> None:
    """Insert child chunks with embeddings into ``document_child_chunks``.

    Args:
        child_chunks:     List of dicts with keys: id, parent_id, document_id,
                          chunk_index, text, embedding.
        organization_id:  Tenant ID — **required**.
        supabase:         Optional client override (for testing).
    """
    if not child_chunks:
        return

    client = supabase or get_supabase()

    rows = [
        {
            "id": chunk["id"],
            "parent_id": chunk["parent_id"],
            "document_id": chunk["document_id"],
            "organization_id": organization_id,
            "ingestion_run_id": ingestion_run_id,
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "embedding": chunk["embedding"],
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
        }
        for chunk in child_chunks
    ]

    # Batch insert to avoid payload limits on large documents
    BATCH_SIZE = get_settings().child_chunk_batch_size  # smaller batch for child chunks (includes embedding vectors)
    try:
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            query = client.table("document_child_chunks").insert(batch)
            await query.execute()
    except Exception as exc:
        logger.error("Failed to store %d child chunks (org=%s): %s", len(rows), organization_id, exc)
        raise RuntimeError(f"Failed to store child chunks: {exc}") from exc
    logger.info("Inserted %d child chunks (org=%s)", len(rows), organization_id)
