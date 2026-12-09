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
import re
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence

from supabase import AsyncClient

from app.core.config import get_settings
from app.core.database import get_supabase
from app.services.evidence_slots import SlotEvidenceBinding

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
    # Appended for positional-constructor compatibility with pre-PR3 callers.
    ingestion_run_id: Optional[str] = None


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
    # Appended for positional-constructor compatibility with pre-PR3 callers.
    ingestion_run_id: Optional[str] = None
    evidence_provenance: tuple[str, ...] = ("semantic",)
    structurally_required: bool = False
    structural_group_ids: tuple[str, ...] = ()
    structural_scope_id: Optional[str] = None
    structural_slice_id: Optional[str] = None
    source_start_offset: Optional[int] = None
    source_end_offset: Optional[int] = None
    # Requirement ownership survives reranking and physical-parent dedupe.
    # Appended for compatibility with positional constructors.
    evidence_slot_ids: tuple[str, ...] = ()
    # Additive source-unit ownership. ``evidence_slot_ids`` remains a legacy
    # diagnostic hint; canonical support must use these bindings when present.
    slot_evidence_bindings: tuple[SlotEvidenceBinding, ...] = ()
    # All active-run child source units for the selected parent. Retrieval
    # ranking remains represented by ``matched_children``; these siblings are
    # available only for exact server-side obligation binding. Appended for
    # positional-constructor compatibility.
    source_children: List[MatchedChildChunk] = field(default_factory=list)


@dataclass(frozen=True)
class ActiveParentPage:
    """One verified active-run page used by structural navigation."""

    parents: tuple[RetrievedParentChunk, ...] = ()
    reached_document_end: bool = True
    status: str = "ok"


@dataclass(frozen=True)
class ActiveDocumentRun:
    """One bot-authorized document and its currently published ingestion run."""

    document_id: str
    document_name: Optional[str]
    ingestion_run_id: str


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
        ingestion_run_id=row.get("ingestion_run_id"),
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
        # Always include the optional scope parameter.  The database retains
        # a legacy three-argument overload, so omitting this key makes an
        # organization-wide request ambiguous to PostgREST.
        "target_bot_id": bot_id,
    }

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
        "query_text": _prepare_hybrid_lexical_query_text(query_text),
        "target_org_id": organization_id,
        "match_count": top_k,
        "target_bot_id": bot_id,
    }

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


class RetrievalScopeFilterError(RuntimeError):
    """Raised when retrieval cannot enforce the requested (document_id, ingestion_run_id) scope."""

    def __init__(self, reason: str, message: str | None = None):
        super().__init__(message or reason)
        self.reason = reason


def _normalize_document_runs(
    document_runs: Optional[Sequence[Any]] = None,
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
) -> tuple[tuple[str, str], ...]:
    """Normalize planner-selected (document_id, ingestion_run_id) pairs."""
    pairs: list[tuple[str, str]] = []
    if document_runs is not None:
        for item in document_runs:
            if isinstance(item, ActiveDocumentRun):
                doc_id, run_id = item.document_id, item.ingestion_run_id
            elif isinstance(item, Mapping):
                doc_id = str(item.get("document_id") or "").strip()
                run_id = str(item.get("ingestion_run_id") or "").strip()
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                doc_id = str(item[0] or "").strip()
                run_id = str(item[1] or "").strip()
            else:
                doc_id = str(
                    getattr(item, "id", None) or getattr(item, "document_id", "") or ""
                ).strip()
                run_id = str(
                    getattr(item, "active_ingestion_run_id", None)
                    or getattr(item, "ingestion_run_id", "")
                    or ""
                ).strip()
            if not doc_id or not run_id:
                raise RetrievalScopeFilterError(
                    "lean_revision_drift_detected",
                    f"Scoped retrieval requires both document_id and ingestion_run_id (got document_id={doc_id!r}, ingestion_run_id={run_id!r})",
                )
            pairs.append((doc_id, run_id))
        return tuple(dict.fromkeys(pairs))

    if document_ids and target_run_id:
        run_str = str(target_run_id).strip()
        if not run_str:
            raise RetrievalScopeFilterError(
                "lean_revision_drift_detected",
                "target_run_id cannot be empty when scoping retrieval",
            )
        for d_id in document_ids:
            doc_str = str(d_id or "").strip()
            if doc_str:
                pairs.append((doc_str, run_str))
        return tuple(dict.fromkeys(pairs))

    return ()


def _verify_and_filter_scoped_rows(
    rows: List[MatchedChildChunk],
    *,
    normalized_runs: tuple[tuple[str, str], ...],
    document_ids: Optional[Sequence[str]],
    target_run_id: Optional[str],
) -> List[MatchedChildChunk]:
    if normalized_runs:
        expected_runs = dict(normalized_runs)
        allowed_pairs = set(normalized_runs)
        for row in rows:
            if row.document_id not in expected_runs:
                raise RetrievalScopeFilterError(
                    "lean_retrieval_scope_filter_unavailable",
                    f"RPC returned out-of-scope document_id={row.document_id!r}",
                )
            if row.ingestion_run_id != expected_runs[row.document_id]:
                raise RetrievalScopeFilterError(
                    "lean_revision_drift_detected",
                    f"RPC returned mismatched ingestion_run_id={row.ingestion_run_id!r} "
                    f"for document_id={row.document_id!r} (expected {expected_runs[row.document_id]!r})",
                )
        return [r for r in rows if (r.document_id, r.ingestion_run_id) in allowed_pairs]

    if document_ids:
        allowed = set(document_ids)
        if any(r.document_id not in allowed for r in rows):
            raise RetrievalScopeFilterError(
                "lean_retrieval_scope_filter_unavailable",
                "RPC returned document outside target_document_ids",
            )
        rows = [r for r in rows if r.document_id in allowed]
    if target_run_id:
        if any(r.ingestion_run_id != target_run_id for r in rows):
            raise RetrievalScopeFilterError(
                "lean_revision_drift_detected",
                f"RPC returned mismatched ingestion_run_id (expected {target_run_id!r})",
            )
        rows = [r for r in rows if r.ingestion_run_id == target_run_id]
    return rows


async def search_child_chunks_parent_aware(
    query_embedding: List[float],
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
    document_runs: Optional[Sequence[Any]] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[MatchedChildChunk]:
    """Retrieve bounded dense representatives for up to ``top_k`` parents."""

    client = supabase or get_supabase()
    settings = get_settings()
    normalized_runs = _normalize_document_runs(document_runs, document_ids, target_run_id)
    rpc_params: dict = {
        "query_embedding": query_embedding,
        "target_org_id": organization_id,
        "parent_match_count": max(0, int(top_k)),
        "child_pool_multiplier": settings.retrieval_child_pool_multiplier,
        "per_parent_child_limit": settings.retrieval_children_per_parent,
        "target_bot_id": bot_id,
    }
    if normalized_runs:
        rpc_params["target_document_ids"] = [doc_id for doc_id, _ in normalized_runs]
        rpc_params["target_document_runs"] = [
            {"document_id": doc_id, "ingestion_run_id": run_id}
            for doc_id, run_id in normalized_runs
        ]
    elif document_ids:
        rpc_params["target_document_ids"] = list(document_ids)
    try:
        response = await client.rpc(
            "match_child_chunks_parent_aware_v2",
            rpc_params,
        ).execute()
    except RetrievalScopeFilterError:
        raise
    except Exception as exc:
        msg = str(exc)
        if "revision_drift" in msg or "active_ingestion_run_id" in msg:
            raise RetrievalScopeFilterError(
                "lean_revision_drift_detected",
                f"Active revision changed during dense retrieval: {exc}",
            ) from exc
        if (normalized_runs or document_ids) and (
            "target_document_runs" in msg
            or "target_document_ids" in msg
            or "scope_filter" in msg
            or "pgrst202" in msg.lower()
            or "could not find" in msg.lower()
        ):
            raise RetrievalScopeFilterError(
                "lean_retrieval_scope_filter_unavailable",
                f"Dense RPC cannot enforce document/revision scope filter: {exc}",
            ) from exc
        logger.error(
            "Parent-aware dense search RPC failed (org=%s): %s",
            organization_id,
            exc,
        )
        raise RuntimeError(f"Parent-aware dense search failed: {exc}") from exc
    rows = [_parse_child_row(row) for row in (response.data or [])]
    return _verify_and_filter_scoped_rows(
        rows,
        normalized_runs=normalized_runs,
        document_ids=document_ids,
        target_run_id=target_run_id,
    )


_THAI_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")
_THAI_LEXICAL_STOPWORDS = frozenset(
    {
        "คือ",
        "อะไร",
        "ไหม",
        "มั้ย",
        "หรือ",
        "หรือไม่",
        "อย่างไร",
        "ยังไง",
        "เท่าไร",
        "เท่าไหร่",
        "กี่",
        "ได้",
        "บ้าง",
        "นะ",
        "ครับ",
        "ค่ะ",
        "คะ",
        "ของ",
        "ใน",
        "ที่",
        "และ",
        "กับ",
        "จาก",
        "ถึง",
        "ให้",
        "เป็น",
        "มี",
        "อยู่",
        "จะ",
        "ไป",
        "มา",
        "ว่า",
        "ซึ่ง",
        "อัน",
        "ใด",
        "ไหน",
        "ผู้",
        "การ",
        "ความ",
        "นี้",
        "นั้น",
        "เหล่านั้น",
        "ดังกล่าว",
        "ช่วย",
        "บอก",
        "สรุป",
        "อธิบาย",
        "ขอ",
        "อยาก",
        "ทราบ",
        "รู้",
        "หน่อย",
    }
)


def _prepare_hybrid_lexical_query_text(query_text: str) -> str:
    """Segment unspaced Thai hybrid queries into space-delimited content tokens.

    Non-Thai queries and short structural locator queries (<= 24 chars matching
    an explicit locator) are returned byte-identically so PostgreSQL 'simple'
    FTS and pg_trgm behavior stays unchanged.
    """

    raw = str(query_text or "")
    if not raw.strip() or not _THAI_CHAR_RE.search(raw):
        return raw

    from app.utils.query_intent import extract_query_locators
    from app.utils.text_normalization import semantic_terms

    stripped = raw.strip()
    if len(stripped) <= 24 and extract_query_locators(stripped):
        return raw

    tokens: list[str] = []
    seen: set[str] = set()
    for term in semantic_terms(stripped):
        if term in seen:
            continue
        if _THAI_CHAR_RE.search(term):
            if term in _THAI_LEXICAL_STOPWORDS or len(term) < 2:
                continue
        seen.add(term)
        tokens.append(term)
        if len(tokens) >= 16:
            break

    return " ".join(tokens) if tokens else raw


async def search_child_chunks_hybrid_parent_aware(
    query_embedding: List[float],
    query_text: str,
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
    document_runs: Optional[Sequence[Any]] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[MatchedChildChunk]:
    """Retrieve bounded hybrid representatives for up to ``top_k`` parents."""

    client = supabase or get_supabase()
    settings = get_settings()
    normalized_runs = _normalize_document_runs(document_runs, document_ids, target_run_id)
    rpc_params: dict = {
        "query_embedding": query_embedding,
        "query_text": _prepare_hybrid_lexical_query_text(query_text),
        "target_org_id": organization_id,
        "parent_match_count": max(0, int(top_k)),
        "child_pool_multiplier": settings.retrieval_child_pool_multiplier,
        "per_parent_child_limit": settings.retrieval_children_per_parent,
        "target_bot_id": bot_id,
    }
    if normalized_runs:
        rpc_params["target_document_ids"] = [doc_id for doc_id, _ in normalized_runs]
        rpc_params["target_document_runs"] = [
            {"document_id": doc_id, "ingestion_run_id": run_id}
            for doc_id, run_id in normalized_runs
        ]
    elif document_ids:
        rpc_params["target_document_ids"] = list(document_ids)
    try:
        response = await client.rpc(
            "match_child_chunks_hybrid_parent_aware_v2",
            rpc_params,
        ).execute()
    except RetrievalScopeFilterError:
        raise
    except Exception as exc:
        msg = str(exc)
        if "revision_drift" in msg or "active_ingestion_run_id" in msg:
            raise RetrievalScopeFilterError(
                "lean_revision_drift_detected",
                f"Active revision changed during hybrid retrieval: {exc}",
            ) from exc
        if (normalized_runs or document_ids) and (
            "target_document_runs" in msg
            or "target_document_ids" in msg
            or "scope_filter" in msg
            or "pgrst202" in msg.lower()
            or "could not find" in msg.lower()
        ):
            raise RetrievalScopeFilterError(
                "lean_retrieval_scope_filter_unavailable",
                f"Hybrid RPC cannot enforce document/revision scope filter: {exc}",
            ) from exc
        logger.error(
            "Parent-aware hybrid search RPC failed (org=%s): %s",
            organization_id,
            exc,
        )
        raise RuntimeError(f"Parent-aware hybrid search failed: {exc}") from exc
    rows = [_parse_child_row(row) for row in (response.data or [])]
    return _verify_and_filter_scoped_rows(
        rows,
        normalized_runs=normalized_runs,
        document_ids=document_ids,
        target_run_id=target_run_id,
    )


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
        .select(
            "id, document_id, ingestion_run_id, chunk_index, text, "
            "page_start, page_end"
        )
        .in_("id", parent_ids)
        .eq("organization_id", organization_id)
    )
    response = await query.execute()

    return {row["id"]: row for row in (response.data or [])}


async def fetch_active_parent_children(
    parent_rows: dict[str, dict],
    organization_id: str,
    *,
    supabase: Optional[AsyncClient] = None,
) -> dict[str, List[MatchedChildChunk]]:
    """Hydrate exact active-run child units for already selected parents."""

    if not parent_rows:
        return {}
    client = supabase or get_supabase()
    response = await (
        client.table("document_child_chunks")
        .select(
            "id, parent_id, document_id, ingestion_run_id, chunk_index, text, "
            "page_start, page_end"
        )
        .in_("parent_id", list(parent_rows))
        .eq("organization_id", organization_id)
        .order("chunk_index")
    ).execute()
    children: dict[str, List[MatchedChildChunk]] = {}
    for row in response.data or []:
        parent_id = str(row.get("parent_id") or "")
        parent = parent_rows.get(parent_id)
        if parent is None:
            continue
        active_run_id = str(parent.get("ingestion_run_id") or "")
        row_run_id = str(row.get("ingestion_run_id") or "")
        if not active_run_id or row_run_id != active_run_id:
            continue
        children.setdefault(parent_id, []).append(_parse_child_row(row))
    return children


async def fetch_active_document_parent_chunks(
    organization_id: str,
    bot_id: str,
    *,
    max_chunks: int | None = None,
    retrieval_source: str = "active_document",
    document_ids: Sequence[str] | None = None,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Fetch only parents from ready documents' currently published runs.

    The document row is resolved first so every parent query carries an exact
    ``ingestion_run_id`` predicate.  This prevents shadow locator reads and
    overview coverage from observing staged or stale runs during re-ingestion.
    """

    documents = await fetch_active_document_runs(
        organization_id=organization_id,
        bot_id=bot_id,
        document_ids=document_ids,
        supabase=supabase,
    )
    if not documents:
        return []

    if max_chunks is not None and max_chunks <= 0:
        return []

    parents: list[RetrievedParentChunk] = []
    for document in documents:
        remaining = (
            None if max_chunks is None else max_chunks - len(parents)
        )
        parents.extend(
            await fetch_active_run_parent_chunks(
                document,
                organization_id=organization_id,
                max_chunks=remaining,
                retrieval_source=retrieval_source,
                supabase=supabase,
            )
        )
        if max_chunks is not None and len(parents) >= max_chunks:
            break
    return parents


async def fetch_active_document_runs(
    organization_id: str,
    bot_id: str,
    *,
    document_ids: Sequence[str] | None = None,
    supabase: Optional[AsyncClient] = None,
) -> List[ActiveDocumentRun]:
    """Resolve authorized active-run keys without reading parent text."""

    client = supabase or get_supabase()
    query = (
        client.table("documents")
        .select("id, name, active_ingestion_run_id")
        .eq("organization_id", organization_id)
        .contains("bot_ids", [bot_id])
        .eq("status", "ready")
    )
    if document_ids:
        query = query.in_("id", list(document_ids))
    documents_response = await query.execute()
    return [
        ActiveDocumentRun(
            document_id=str(document["id"]),
            document_name=document.get("name"),
            ingestion_run_id=str(document["active_ingestion_run_id"]),
        )
        for document in (documents_response.data or [])
        if document.get("active_ingestion_run_id")
    ]


async def fetch_active_run_parent_chunks(
    document: ActiveDocumentRun,
    *,
    organization_id: str,
    max_chunks: int | None = None,
    retrieval_source: str = "active_document",
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Read one exact active run in bounded PostgREST pages."""

    if max_chunks is not None and max_chunks <= 0:
        return []

    client = supabase or get_supabase()
    page_size = 500
    parents: list[RetrievedParentChunk] = []
    offset = 0
    while max_chunks is None or len(parents) < max_chunks:
        remaining = (
            page_size
            if max_chunks is None
            else min(page_size, max_chunks - len(parents))
        )
        response = await (
            client.table("document_parent_chunks")
            .select(
                "id, document_id, ingestion_run_id, chunk_index, text, "
                "page_start, page_end"
            )
            .eq("organization_id", organization_id)
            .eq("document_id", document.document_id)
            .eq("ingestion_run_id", document.ingestion_run_id)
            .order("page_start")
            .order("chunk_index")
            .range(offset, offset + remaining - 1)
        ).execute()
        batch = response.data or []
        parents.extend(
            RetrievedParentChunk(
                id=row["id"],
                document_id=row["document_id"],
                ingestion_run_id=(
                    row.get("ingestion_run_id") or document.ingestion_run_id
                ),
                document_name=document.document_name,
                chunk_index=row["chunk_index"],
                text=row["text"],
                page_start=row.get("page_start"),
                page_end=row.get("page_end"),
                retrieval_source=retrieval_source,
            )
            for row in batch
        )
        if len(batch) < remaining:
            break
        offset += remaining
    return parents


async def fetch_document_overview_chunks(
    organization_id: str,
    bot_id: str,
    *,
    max_chunks: int | None = None,
    document_ids: Sequence[str] | None = None,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Fetch active linked-document parents for whole-document coverage."""

    return await fetch_active_document_parent_chunks(
        organization_id=organization_id,
        bot_id=bot_id,
        max_chunks=max_chunks,
        retrieval_source="document_coverage",
        document_ids=document_ids,
        supabase=supabase,
    )



async def fetch_active_parent_page(
    *,
    document_id: str,
    ingestion_run_id: str,
    organization_id: str,
    bot_id: str,
    start_chunk_index: int,
    limit: int,
    supabase: Optional[AsyncClient] = None,
) -> ActiveParentPage:
    """Read a bounded source-ordered page from one eligible active run."""

    page_limit = max(1, int(limit))
    client = supabase or get_supabase()
    document_response = await (
        client.table("documents")
        .select("id, name, active_ingestion_run_id")
        .eq("id", document_id)
        .eq("organization_id", organization_id)
        .contains("bot_ids", [bot_id])
        .eq("status", "ready")
        .limit(1)
    ).execute()
    documents = document_response.data or []
    if not documents:
        return ActiveParentPage(status="document_not_eligible")
    active_run_id = documents[0].get("active_ingestion_run_id")
    if not active_run_id or active_run_id != ingestion_run_id:
        return ActiveParentPage(status="active_run_mismatch")

    response = await (
        client.table("document_parent_chunks")
        .select(
            "id, document_id, ingestion_run_id, chunk_index, text, "
            "page_start, page_end"
        )
        .eq("organization_id", organization_id)
        .eq("document_id", document_id)
        .eq("ingestion_run_id", ingestion_run_id)
        .gte("chunk_index", max(0, int(start_chunk_index)))
        .order("chunk_index")
        # PostgREST ranges are inclusive; request one look-ahead row.
        .range(0, page_limit)
    ).execute()
    raw_rows = response.data or []
    reached_end = len(raw_rows) <= page_limit
    rows = raw_rows[:page_limit]
    if any(
        row.get("document_id") != document_id
        or (row.get("ingestion_run_id") or ingestion_run_id) != ingestion_run_id
        for row in rows
    ):
        return ActiveParentPage(status="active_run_mismatch")

    parents = tuple(
        RetrievedParentChunk(
            id=row["id"],
            document_id=row["document_id"],
            document_name=documents[0].get("name"),
            chunk_index=row["chunk_index"],
            text=row["text"],
            page_start=row.get("page_start"),
            page_end=row.get("page_end"),
            retrieval_source="structural_navigation",
            ingestion_run_id=row.get("ingestion_run_id") or ingestion_run_id,
            evidence_provenance=(),
        )
        for row in rows
    )
    return ActiveParentPage(
        parents=parents,
        reached_document_end=reached_end,
    )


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
    active_runs: dict[str, str] = {}
    eligible_anchors: list[RetrievedParentChunk] = []

    for anchor in anchor_chunks:
        document_order.setdefault(anchor.document_id, len(document_order))
        if anchor.document_id not in active_runs:
            document_response = await (
                client.table("documents")
                .select("id, active_ingestion_run_id")
                .eq("id", anchor.document_id)
                .eq("organization_id", organization_id)
                .eq("status", "ready")
                .limit(1)
            ).execute()
            document_rows = document_response.data or []
            if not document_rows:
                logger.warning(
                    "Adjacent parent document is not eligible (document=%s, org=%s)",
                    anchor.document_id,
                    organization_id,
                )
                continue
            active_run_id = document_rows[0].get("active_ingestion_run_id")
            if not active_run_id:
                continue
            active_runs[anchor.document_id] = active_run_id

        active_run_id = active_runs[anchor.document_id]
        if (
            anchor.ingestion_run_id is not None
            and anchor.ingestion_run_id != active_run_id
        ):
            logger.warning(
                "Adjacent parent anchor is stale (parent=%s, run=%s, active=%s)",
                anchor.id,
                anchor.ingestion_run_id,
                active_run_id,
            )
            continue
        eligible_anchors.append(anchor)
        start_index = max(0, anchor.chunk_index - before)
        end_index = anchor.chunk_index + after
        response = await (
            client.table("document_parent_chunks")
            .select(
                "id, document_id, ingestion_run_id, chunk_index, text, "
                "page_start, page_end"
            )
            .eq("organization_id", organization_id)
            .eq("document_id", anchor.document_id)
            .eq("ingestion_run_id", active_run_id)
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
                ingestion_run_id=row.get("ingestion_run_id") or active_run_id,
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
    # range response. Preserve it only when its run ID proves that it belongs
    # to the current publication; a run-less anchor could be a stale row.
    for anchor in eligible_anchors:
        if anchor.ingestion_run_id == active_runs.get(anchor.document_id):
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
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
    document_runs: Optional[Sequence[Any]] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Full Parent-Child retrieval pipeline.

    1. Search a bounded child pool and select up to Top-K unique parents
    2. Retain bounded representative children for those parents
    3. Fetch full parent chunk text (with org_id filter)
    4. Aggregate children under their parents, keep best similarity score

    Args:
        query_embedding:  The query vector (1024-dim).
        organization_id:  Tenant ID — **required** for data isolation.
        bot_id:           Optional bot ID — only search that bot's documents.
        document_ids:     Optional document ID whitelist.
        target_run_id:    Optional active ingestion run ID constraint.
        document_runs:    Optional (document_id, ingestion_run_id) pairs enforced before top_k.
        top_k:            Maximum unique parent candidates (default 20).
        supabase:         Optional client override (for testing).

    Returns:
        List of ``RetrievedParentChunk`` sorted by best_child_similarity
        (descending). Ready for reranking.
    """
    matched_children = await search_child_chunks_parent_aware(
        query_embedding=query_embedding,
        organization_id=organization_id,
        bot_id=bot_id,
        document_ids=document_ids,
        target_run_id=target_run_id,
        document_runs=document_runs,
        top_k=top_k,
        supabase=supabase,
    )

    return await _parents_from_matched_children(
        matched_children=matched_children,
        organization_id=organization_id,
        supabase=supabase,
        limit=top_k,
        max_children_per_parent=get_settings().retrieval_children_per_parent,
        document_ids=document_ids,
        target_run_id=target_run_id,
        document_runs=document_runs,
    )


async def search_parent_chunks_hybrid(
    query_embedding: List[float],
    query_text: str,
    organization_id: str,
    *,
    bot_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
    document_runs: Optional[Sequence[Any]] = None,
    top_k: int = 20,
    supabase: Optional[AsyncClient] = None,
) -> List[RetrievedParentChunk]:
    """Full hybrid retrieval pipeline.

    Merges bounded dense and lexical child pools, selects up to ``top_k``
    unique parents, and returns those parents sorted by best hybrid score.
    """
    matched_children = await search_child_chunks_hybrid_parent_aware(
        query_embedding=query_embedding,
        query_text=query_text,
        organization_id=organization_id,
        bot_id=bot_id,
        document_ids=document_ids,
        target_run_id=target_run_id,
        document_runs=document_runs,
        top_k=top_k,
        supabase=supabase,
    )

    return await _parents_from_matched_children(
        matched_children=matched_children,
        organization_id=organization_id,
        supabase=supabase,
        limit=top_k,
        max_children_per_parent=get_settings().retrieval_children_per_parent,
        document_ids=document_ids,
        target_run_id=target_run_id,
        document_runs=document_runs,
    )


async def _parents_from_matched_children(
    *,
    matched_children: List[MatchedChildChunk],
    organization_id: str,
    supabase: Optional[AsyncClient] = None,
    limit: int | None = None,
    max_children_per_parent: int | None = None,
    document_ids: Optional[Sequence[str]] = None,
    target_run_id: Optional[str] = None,
    document_runs: Optional[Sequence[Any]] = None,
) -> List[RetrievedParentChunk]:
    """Map matched child chunks to parent chunks and aggregate scores."""

    if not matched_children:
        return []

    normalized_runs = _normalize_document_runs(
        document_runs=document_runs,
        document_ids=document_ids,
        target_run_id=target_run_id,
    )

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
    source_children = await fetch_active_parent_children(
        parent_map,
        organization_id,
        supabase=supabase,
    )

    # Step 4 — Aggregate: group children under their parents
    parent_children: dict[str, List[MatchedChildChunk]] = {}
    for child in matched_children:
        parent_children.setdefault(child.parent_id, []).append(child)

    results: List[RetrievedParentChunk] = []
    for parent_id, children in parent_children.items():
        children = sorted(children, key=lambda child: child.similarity, reverse=True)
        if max_children_per_parent is not None:
            children = children[: max(1, int(max_children_per_parent))]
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
                ingestion_run_id=(
                    parent_row.get("ingestion_run_id")
                    or (children[0].ingestion_run_id if children else None)
                ),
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
                matched_children=children,
                source_children=source_children.get(parent_id, []),
            )
        )

    if normalized_runs:
        expected_runs = dict(normalized_runs)
        allowed_pairs = set(normalized_runs)
        for p in results:
            if p.document_id not in expected_runs:
                raise RetrievalScopeFilterError(
                    "lean_retrieval_scope_filter_unavailable",
                    f"Parent chunk {p.id!r} belongs to out-of-scope document_id={p.document_id!r}",
                )
            if p.ingestion_run_id != expected_runs[p.document_id]:
                raise RetrievalScopeFilterError(
                    "lean_revision_drift_detected",
                    f"Parent chunk {p.id!r} has ingestion_run_id={p.ingestion_run_id!r} "
                    f"(expected {expected_runs[p.document_id]!r})",
                )
        results = [p for p in results if (p.document_id, p.ingestion_run_id) in allowed_pairs]
    else:
        if document_ids:
            allowed = set(document_ids)
            results = [p for p in results if p.document_id in allowed]
        if target_run_id:
            results = [p for p in results if p.ingestion_run_id == target_run_id]

    # Sort by best child similarity (descending)
    results.sort(key=lambda r: r.best_child_similarity, reverse=True)

    if limit is not None:
        return results[: max(0, int(limit))]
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
    BATCH_SIZE = min(get_settings().child_chunk_batch_size, 8)  # smaller batch for child chunks (includes embedding vectors)
    try:
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            for attempt in range(3):
                try:
                    query = client.table("document_child_chunks").insert(batch)
                    await query.execute()
                    break
                except Exception as exc:
                    if ("57014" in str(exc) or "statement timeout" in str(exc).lower()) and attempt < 2:
                        import asyncio
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    raise
    except Exception as exc:
        logger.error("Failed to store %d child chunks (org=%s): %s", len(rows), organization_id, exc)
        raise RuntimeError(f"Failed to store child chunks: {exc}") from exc
    logger.info("Inserted %d child chunks (org=%s)", len(rows), organization_id)
