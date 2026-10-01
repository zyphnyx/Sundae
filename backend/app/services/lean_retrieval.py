"""Authorized retrieval candidates without legacy slot-completeness vetoes.

Ranking establishes relevance, never factual support. Document and structural
scope remain hard boundaries; lean_answer proves the delivered claims.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import replace
from time import perf_counter
from typing import Any

from app.core.config import get_settings
from app.services.ai_models import get_reranker_service
from app.services.locator_navigation import StructuralNavigationStatus
from app.services.query_transformer import fallback_transformed_query
from app.services.rag_pipeline import RerankedResult, _select_overview_coverage, retrieve_and_rerank
from app.services.vector_search import (
    fetch_document_overview_chunks,
    search_parent_chunks,
    search_parent_chunks_hybrid,
)
from app.utils.document_structure import LocatorResolutionStatus
from app.utils.query_intent import QueryIntent


async def _status(callback: Any, stage: str) -> None:
    if callback is not None:
        result = callback(stage, {})
        if inspect.isawaitable(result):
            await result


async def plan_lean_retrieval(
    *,
    plan: Any,
    organization_id: str,
    bot_id: str,
    supabase: Any,
    retrieval_top_k: int,
    rerank_top_k: int,
    transform_fn: Any,
    embedding_factory: Any,
    retrieve_fn: Any,
    locator_resolver_fn: Any,
    navigation_fn: Any,
    context_budget_chars: int,
    status_callback: Any = None,
) -> Any:
    from app.services.query_orchestrator import PlannedRetrieval, QueryTimings

    if not organization_id.strip() or not bot_id.strip():
        raise ValueError("lean retrieval requires an organization and bot")
    settings = get_settings()
    # This setting belongs only to the experimental path; legacy callers keep
    # their existing top-k policy. Public requests cannot change it.
    rerank_top_k = settings.rag_lean_top_k
    relevance_floor = settings.rag_lean_min_rerank_score
    started = perf_counter()
    query = plan.retrieval_query or plan.standalone_query
    transformed = fallback_transformed_query(query, "lean_semantic_query")
    locator = plan.locator_plan
    navigation = None
    document_ids = {document.id for document in plan.resolved_documents}
    specification = plan.answer_spec
    explicit_document = bool(specification and any(
        key in specification.scope for key in ("document", "document_name", "file", "file_name")
    ))

    def result(parents: list, decision: str, *, retrieved: int = 0, embedding: list | None = None) -> Any:
        filtered = [parent for parent in parents if not document_ids or parent.document_id in document_ids]
        return PlannedRetrieval(
            plan=replace(plan, locator_plan=locator),
            transformed_query=transformed,
            query_embedding=embedding or [],
            rag_result=RerankedResult(
                parent_chunks=filtered,
                surviving_texts=[parent.text for parent in filtered],
                decision=decision,
                retrieval_count=retrieved,
                evidence_count=len(filtered),
                context_budget_chars=context_budget_chars,
                structural_navigation_status=navigation.status.value if navigation else "not_applicable",
                structural_reason_code=navigation.reason_code.value if navigation else "NOT_APPLICABLE",
                coverage_mode="bounded_summary" if plan.effective_intent in {
                    QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE,
                } else None,
            ),
            timings=QueryTimings(total_seconds=perf_counter() - started),
            locator_plan=locator,
            structural_navigation=navigation,
            answer_path="lean",
        )

    if explicit_document and not document_ids:
        return result([], "lean_document_scope_unresolved")

    if locator.mentions:
        await _status(status_callback, "navigating_structure")
        try:
            locator = replace(await locator_resolver_fn(
                locator, organization_id=organization_id, bot_id=bot_id, supabase=supabase,
            ), shadow_mode=False)
            navigation = await navigation_fn(
                locator, organization_id=organization_id, bot_id=bot_id,
                context_budget_chars=context_budget_chars, supabase=supabase,
            )
        except Exception:
            return result([], "lean_locator_resolution_error")
        if navigation.status is StructuralNavigationStatus.SUFFICIENT:
            return result(list(navigation.parent_chunks), "lean_structural_candidates",
                          retrieved=len(navigation.parent_chunks))
        if navigation.status not in {
            StructuralNavigationStatus.AMBIGUOUS, StructuralNavigationStatus.NOT_FOUND,
        }:
            return result([], f"lean_locator_{navigation.status.value}")

    await _status(status_callback, "embedding_query")
    embedding = await embedding_factory().embed_query(transformed.canonical_query)
    await _status(status_callback, "retrieving")
    if retrieve_fn is not retrieve_and_rerank:
        # Internal test/service injection receives no legacy obligations.
        candidates = await retrieve_fn(
            query_text=transformed.canonical_query, query_embedding=embedding,
            organization_id=organization_id, bot_id=bot_id,
            retrieval_top_k=retrieval_top_k, rerank_top_k=rerank_top_k,
            lexical_query_text=transformed.lexical_query, evidence_query_text=plan.standalone_query,
            query_intent=None, comparison_terms=(), comparison_plan=None, evidence_slot_plan=None,
        )
        parents = list(candidates.parent_chunks)
    else:
        try:
            parents = await search_parent_chunks_hybrid(
                query_embedding=embedding, query_text=transformed.lexical_query,
                organization_id=organization_id, bot_id=bot_id,
                top_k=max(1, retrieval_top_k), supabase=supabase,
            )
        except RuntimeError:
            parents = await search_parent_chunks(
                query_embedding=embedding, organization_id=organization_id, bot_id=bot_id,
                top_k=max(1, retrieval_top_k), supabase=supabase,
            )
        if plan.effective_intent in {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE}:
            coverage = await fetch_document_overview_chunks(
                organization_id=organization_id, bot_id=bot_id,
                max_chunks=max(24, retrieval_top_k), supabase=supabase,
            )
            parents = list({parent.id: parent for parent in [*parents, *coverage]}.values())
    retrieved = len(parents)
    parents = [parent for parent in parents if not document_ids or parent.document_id in document_ids]
    if not parents:
        return result([], "lean_no_scoped_candidates", retrieved=retrieved, embedding=embedding)

    if locator.mentions:
        # Hybrid fallback can disambiguate an anchor only by recovering one
        # uniquely eligible active scope. A matching ordinal in arbitrary
        # prose or an adjacent section never proves that boundary.
        narrowed = []
        for resolution in locator.resolutions:
            matches = [anchor for anchor in resolution.candidates if any(
                parent.document_id == anchor.document_id
                and parent.ingestion_run_id == anchor.ingestion_run_id
                and parent.id in {anchor.parent_id, *anchor.continuation_parent_ids}
                for parent in parents
            )]
            if len(matches) != 1:
                return result([], "lean_locator_ambiguous_after_hybrid", retrieved=retrieved, embedding=embedding)
            anchor = matches[0]
            scopes = tuple(scope for scope in resolution.candidate_scopes if scope.anchor.anchor_id == anchor.anchor_id)
            narrowed.append(replace(resolution, status=LocatorResolutionStatus.RESOLVED,
                                    selected=(anchor,), selected_scopes=scopes))
        if len(narrowed) != len(locator.mentions):
            return result([], "lean_locator_scope_unproven", retrieved=retrieved, embedding=embedding)
        locator = locator.with_resolutions(narrowed)
        navigation = await navigation_fn(
            locator, organization_id=organization_id, bot_id=bot_id,
            context_budget_chars=context_budget_chars, supabase=supabase,
        )
        if navigation.status is not StructuralNavigationStatus.SUFFICIENT:
            return result([], "lean_locator_boundary_unproven", retrieved=retrieved, embedding=embedding)
        return result(list(navigation.parent_chunks), "lean_hybrid_locator_recovery",
                      retrieved=retrieved, embedding=embedding)

    await _status(status_callback, "reranking")
    try:
        rankings = await get_reranker_service().rerank(
            query=plan.standalone_query, passages=[parent.text for parent in parents],
            top_k=max(1, rerank_top_k), score_threshold=0.0,
        )
    except RuntimeError:
        rankings = []
    selected = []
    seen = set()
    invalid_score = False
    for ranking in rankings:
        index = getattr(ranking, "original_index", None)
        score = getattr(ranking, "score", None)
        valid_score = (isinstance(score, (int, float)) and not isinstance(score, bool)
                       and math.isfinite(score) and 0 <= score <= 1)
        if not valid_score:
            invalid_score = True
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(parents) and index not in seen:
            selected.append(replace(parents[index], reranker_score=score if valid_score else None))
            seen.add(index)
    overview = plan.effective_intent in {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_OUTLINE}
    if relevance_floor > 0 and not overview:
        if invalid_score:
            return result([], "lean_relevance_score_invalid", retrieved=retrieved, embedding=embedding)
        if not selected:
            return result([], "lean_relevance_score_missing", retrieved=retrieved, embedding=embedding)
        if max(parent.reranker_score for parent in selected) < relevance_floor:
            return result([], "lean_relevance_floor", retrieved=retrieved, embedding=embedding)
    if not selected:
        selected = parents[:max(1, rerank_top_k)]
    if overview:
        selected = _select_overview_coverage(parents, limit=max(1, rerank_top_k))
    return result(selected, "lean_ranked_candidates", retrieved=retrieved, embedding=embedding)
