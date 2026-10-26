"""Shadow-mode structural locator resolution against active document parents."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import re
from threading import RLock
from time import monotonic, perf_counter
from typing import Sequence

from supabase import AsyncClient

from app.services.vector_search import (
    RetrievedParentChunk,
    fetch_active_document_runs,
    fetch_active_run_parent_chunks,
)
from app.utils.document_structure import (
    DocumentStructureIndex,
    LocatorMention,
    LocatorPlan,
    LocatorResolution,
    LocatorResolutionStatus,
    LocatorSpecificity,
    StructuralAnchor,
    StructuralScope,
    build_document_structure_indexes,
    normalized_heading_key,
)


_STRUCTURE_CACHE_TTL_SECONDS = 300.0
_STRUCTURE_CACHE_MAX_ENTRIES = 64


@dataclass(frozen=True)
class _CachedStructureIndex:
    index: DocumentStructureIndex
    cached_at: float


_STRUCTURE_INDEX_CACHE: OrderedDict[
    tuple[str, str],
    _CachedStructureIndex,
] = OrderedDict()
_STRUCTURE_INDEX_CACHE_LOCK = RLock()


def clear_structure_index_cache() -> None:
    """Clear process-local structural indexes (tests and controlled reloads)."""

    with _STRUCTURE_INDEX_CACHE_LOCK:
        _STRUCTURE_INDEX_CACHE.clear()


def _cached_index(key: tuple[str, str]) -> DocumentStructureIndex | None:
    now = monotonic()
    with _STRUCTURE_INDEX_CACHE_LOCK:
        entry = _STRUCTURE_INDEX_CACHE.get(key)
        if entry is None:
            return None
        if now - entry.cached_at > _STRUCTURE_CACHE_TTL_SECONDS:
            del _STRUCTURE_INDEX_CACHE[key]
            return None
        _STRUCTURE_INDEX_CACHE.move_to_end(key)
        return entry.index


def _store_cached_index(index: DocumentStructureIndex) -> None:
    key = (index.document_id, index.ingestion_run_id)
    with _STRUCTURE_INDEX_CACHE_LOCK:
        # A newly published run naturally invalidates the prior run's index.
        for existing_key in tuple(_STRUCTURE_INDEX_CACHE):
            if existing_key[0] == index.document_id and existing_key != key:
                del _STRUCTURE_INDEX_CACHE[existing_key]
        _STRUCTURE_INDEX_CACHE[key] = _CachedStructureIndex(index, monotonic())
        _STRUCTURE_INDEX_CACHE.move_to_end(key)
        while len(_STRUCTURE_INDEX_CACHE) > _STRUCTURE_CACHE_MAX_ENTRIES:
            _STRUCTURE_INDEX_CACHE.popitem(last=False)


async def load_active_structure_indexes(
    *,
    organization_id: str,
    bot_id: str,
    supabase: AsyncClient | None = None,
) -> tuple[tuple[DocumentStructureIndex, ...], tuple[dict[str, object], ...]]:
    """Load bot-authorized indexes, reading parent rows only on cache misses."""

    documents = await fetch_active_document_runs(
        organization_id=organization_id,
        bot_id=bot_id,
        supabase=supabase,
    )
    indexes: list[DocumentStructureIndex] = []
    metrics: list[dict[str, object]] = []
    for document in documents:
        load_started_at = perf_counter()
        key = (document.document_id, document.ingestion_run_id)
        index = _cached_index(key)
        cache_hit = index is not None
        rows_read = 0
        if index is None:
            parents = await fetch_active_run_parent_chunks(
                document,
                organization_id=organization_id,
                retrieval_source="structure_index",
                supabase=supabase,
            )
            rows_read = len(parents)
            if not parents:
                continue
            index = build_document_structure_indexes(parents)[0]
            _store_cached_index(index)
        indexes.append(index)
        metrics.append(
            {
                "document_id": document.document_id,
                "ingestion_run_id": document.ingestion_run_id,
                "cache_hit": cache_hit,
                "rows_read": rows_read,
                "index_build_seconds": 0.0 if cache_hit else index.build_seconds,
                "load_seconds": perf_counter() - load_started_at,
                "parent_count": index.parent_count,
                "anchor_count": len(index.anchors),
            }
        )
    return tuple(indexes), tuple(metrics)


def _indexes_from_parents(
    parents: Sequence[RetrievedParentChunk],
) -> tuple[DocumentStructureIndex, ...]:
    return build_document_structure_indexes(parents)


def _anchors_from_parents(
    parents: Sequence[RetrievedParentChunk],
) -> tuple[StructuralAnchor, ...]:
    """Compatibility helper backed by the canonical active-run indexes."""

    return tuple(
        anchor
        for index in _indexes_from_parents(parents)
        for anchor in index.anchors
    )


def _scope_by_anchor_id(
    indexes: Sequence[DocumentStructureIndex],
) -> dict[str, StructuralScope]:
    return {
        scope.anchor.anchor_id: scope
        for index in indexes
        for scope in index.scopes
    }


def _named_candidates(
    mention: LocatorMention,
    anchors: Sequence[StructuralAnchor],
) -> tuple[tuple[StructuralAnchor, ...], str, float]:
    wanted = normalized_heading_key(mention.name)
    if not wanted:
        return (), "named_heading_empty", 0.0

    exact = tuple(
        anchor
        for anchor in anchors
        if wanted
        in {
            normalized_heading_key(anchor.title),
            normalized_heading_key(anchor.raw_heading),
        }
    )
    if exact:
        return exact, "named_heading_exact", 0.95

    scored: list[tuple[float, StructuralAnchor]] = []
    for anchor in anchors:
        candidate = normalized_heading_key(anchor.title or anchor.raw_heading)
        if not candidate:
            continue
        score = SequenceMatcher(None, wanted, candidate).ratio()
        if score >= 0.90:
            scored.append((score, anchor))
    scored.sort(key=lambda item: (-item[0], item[1].chunk_index))
    if not scored:
        return (), "named_heading_not_found", 0.0
    strongest = scored[0][0]
    candidates = tuple(anchor for score, anchor in scored if score >= strongest - 0.03)
    return candidates, "named_heading_ocr_tolerant", strongest


def _statutory_marker(raw_text: str) -> str | None:
    """Preserve explicit statutory vocabulary within the shared article level."""
    match = re.match(r"^\s*(มาตรา|กฎ)(?:\s*ที่)?\s*[0-9๐-๙]", raw_text)
    return match.group(1) if match else None


def _is_penalty_or_cross_reference_anchor(anchor: StructuralAnchor) -> bool:
    """Identify cross-reference enumerations or penalty clauses mentioning sections."""
    text = " ".join(v for v in (anchor.raw_heading, anchor.title) if v)
    thai_articles = len(re.findall(r"มาตรา\s*[0-9๐-๙]+", text))
    eng_articles = len(re.findall(r"\b(?:article|section)\s*\d+", text, re.IGNORECASE))
    if thai_articles > 1 or eng_articles > 1:
        return True
    if re.search(
        r"ต้องระวางโทษ|ระวางโทษจำคุก|ระวางโทษปรับ|โทษทางอาญา|โทษทางปกครอง|"
        r"\b(?:shall be punished|subject to a penalty|liable to a fine)\b",
        text,
        re.IGNORECASE,
    ):
        return True
    return False


def _is_explicit_toc_query(query_text: str | None, mention_text: str | None = None) -> bool:
    target = f"{query_text or ''} {mention_text or ''}".lower()
    return bool(
        re.search(
            r"\b(?:สารบั+ญ|สารบรรณ|ตารางสารบัญ|table\s+of\s+contents|contents|toc|หน้าไหน|อยู่หน้า|page\s+number)\b",
            target,
            re.IGNORECASE,
        )
    )


def _resolve_one(
    mention: LocatorMention,
    anchors: Sequence[StructuralAnchor],
    scopes_by_anchor_id: dict[str, StructuralScope] | None = None,
    query_text: str | None = None,
) -> LocatorResolution:
    # Structural depth is shared, but an explicit statutory marker is an
    # identity constraint. Ordinal equality alone cannot prove that identity.
    marker = _statutory_marker(mention.raw_text)
    if marker is not None:
        anchors = tuple(
            anchor for anchor in anchors
            if _statutory_marker(anchor.raw_heading) == marker
        )
    confidence = 0.0
    if mention.ordinal is not None and mention.name:
        if mention.kind is not None:
            ordinal_candidates = tuple(
                anchor
                for anchor in anchors
                if anchor.ordinal == mention.ordinal
                and (anchor.kind == mention.kind or anchor.kind == "ordinal")
            )
        else:
            ordinal_candidates = tuple(
                anchor for anchor in anchors if anchor.ordinal == mention.ordinal
            )
        named_candidates, named_reason, confidence = _named_candidates(
            mention, anchors
        )
        named_ids = {anchor.anchor_id for anchor in named_candidates}
        candidates = tuple(
            anchor for anchor in ordinal_candidates if anchor.anchor_id in named_ids
        )
        if ordinal_candidates and named_candidates and not candidates:
            all_candidates = tuple(
                dict.fromkeys((*ordinal_candidates, *named_candidates))
            )
            candidate_scopes = tuple(
                scope
                for anchor in all_candidates
                if (scope := (scopes_by_anchor_id or {}).get(anchor.anchor_id))
                is not None
            )
            return LocatorResolution(
                mention=mention,
                status=LocatorResolutionStatus.AMBIGUOUS,
                candidates=all_candidates,
                candidate_scopes=candidate_scopes,
                confidence=0.0,
                reason="ordinal_and_named_heading_conflict",
            )
        reason = f"ordinal_and_{named_reason}"
        confidence = min(0.95, confidence)
    elif mention.specificity is LocatorSpecificity.NAMED:
        candidates, reason, confidence = _named_candidates(mention, anchors)
    elif mention.kind is not None and mention.ordinal is not None:
        candidates = tuple(
            anchor
            for anchor in anchors
            if anchor.kind == mention.kind and anchor.ordinal == mention.ordinal
        )
        reason = "exact_kind_and_ordinal"
        confidence = 1.0
        if len(candidates) > 1:
            primary_candidates = tuple(
                anchor
                for anchor in candidates
                if not _is_penalty_or_cross_reference_anchor(anchor)
            )
            if len(primary_candidates) == 1:
                candidates = primary_candidates
                confidence = 0.95
                reason = "exact_kind_and_ordinal_primary_disambiguated"
        if not candidates and mention.kind in {"section", "article"}:
            # Native/OCR headings such as ``12. Governance section 12`` or
            # hierarchical dotted headings such as ``5.3 Optimizer`` / ``3.4.1 ...``
            # are indexed as ordinal headings. Apply the same bounded relaxation
            # used by the evidence binder. Duplicate ordinals remain ambiguous.
            candidates = tuple(
                anchor
                for anchor in anchors
                if anchor.kind == "ordinal"
                and anchor.ordinal == mention.ordinal
                and (
                    "." in (mention.ordinal or "")
                    or (
                        mention.kind == "section"
                        and re.search(
                            r"\b(?:section|chapter|part)\b|หมวด|บท|ส่วน",
                            " ".join(
                                value
                                for value in (anchor.raw_heading, anchor.title)
                                if value
                            ),
                            re.IGNORECASE,
                        )
                    )
                )
            )
            if candidates:
                reason = "section_ordinal_visible_kind_relaxed"
                confidence = 0.9
    elif mention.ordinal is not None:
        candidates = tuple(
            anchor for anchor in anchors if anchor.ordinal == mention.ordinal
        )
        reason = "unknown_kind_ordinal_candidates"
        confidence = 0.85
    else:
        candidates = ()
        reason = "unsupported_locator_mention"

    if len(candidates) > 1:
        is_toc = _is_explicit_toc_query(query_text, mention.raw_text)
        from collections import defaultdict
        grouped: dict[tuple[str, str], list[StructuralAnchor]] = defaultdict(list)
        for anchor in candidates:
            grouped[(anchor.document_id, anchor.ingestion_run_id)].append(anchor)

        filtered_candidates: list[StructuralAnchor] = []
        applied_preference = False
        for group_anchors in grouped.values():
            if len(group_anchors) > 1:
                if is_toc:
                    toc_in_group = [a for a in group_anchors if getattr(a, "detection_source", "text_heading") == "toc_entry"]
                    if toc_in_group:
                        filtered_candidates.extend(toc_in_group)
                        applied_preference = True
                        continue
                else:
                    body_in_group = [a for a in group_anchors if getattr(a, "detection_source", "text_heading") != "toc_entry"]
                    if body_in_group:
                        filtered_candidates.extend(body_in_group)
                        applied_preference = True
                        continue
            filtered_candidates.extend(group_anchors)

        candidates = tuple(filtered_candidates)
        if applied_preference:
            if is_toc:
                reason = "toc_entry_preferred_for_navigation_request"
            else:
                reason = "body_preferred_over_toc_entry"
            if len(candidates) == 1:
                confidence = 0.95

    candidate_scopes = tuple(
        scope
        for anchor in candidates
        if (scope := (scopes_by_anchor_id or {}).get(anchor.anchor_id)) is not None
    )
    if not candidates:
        return LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.NOT_FOUND,
            reason=f"{reason}_not_found",
        )
    if len(candidates) == 1:
        return LocatorResolution(
            mention=mention,
            status=LocatorResolutionStatus.RESOLVED,
            candidates=candidates,
            selected=candidates,
            candidate_scopes=candidate_scopes,
            selected_scopes=candidate_scopes,
            confidence=confidence,
            reason=reason,
        )
    return LocatorResolution(
        mention=mention,
        status=LocatorResolutionStatus.AMBIGUOUS,
        candidates=candidates,
        candidate_scopes=candidate_scopes,
        confidence=0.0,
        reason=f"{reason}_ambiguous",
    )


def resolve_locator_plan_against_parents(
    plan: LocatorPlan,
    parents: Sequence[RetrievedParentChunk],
) -> LocatorPlan:
    """Resolve mentions using only proven anchors from active parent rows."""

    if not plan.mentions:
        return plan
    indexes = _indexes_from_parents(parents)
    return resolve_locator_plan_against_indexes(plan, indexes)


def resolve_locator_plan_with_kind_relaxation_against_parents(
    plan: LocatorPlan,
    parents: Sequence[RetrievedParentChunk],
) -> LocatorPlan:
    """Resolve a not-found explicit kind inside semantic candidates only.

    The original mention remains attached to the resolution for auditability.
    Only kind is relaxed; ordinal/name identity, active-run isolation, and the
    unique-candidate requirement remain unchanged. Multiple same-ordinal
    candidates therefore produce ``AMBIGUOUS`` rather than an arbitrary pick.
    """

    if not plan.mentions or not parents:
        return plan
    indexes = _indexes_from_parents(parents)
    anchors = tuple(anchor for index in indexes for anchor in index.anchors)
    scopes_by_anchor_id = _scope_by_anchor_id(indexes)
    resolutions: list[LocatorResolution] = []
    for mention in plan.mentions:
        exact = _resolve_one(mention, anchors, scopes_by_anchor_id)
        if (
            exact.status is LocatorResolutionStatus.NOT_FOUND
            and mention.kind is not None
            and mention.ordinal is not None
        ):
            relaxed_mention = replace(
                mention,
                kind=None,
                specificity=LocatorSpecificity.UNDERSPECIFIED,
            )
            relaxed = _resolve_one(
                relaxed_mention,
                anchors,
                scopes_by_anchor_id,
            )
            exact = replace(
                relaxed,
                mention=mention,
                # Candidate parents only prove the anchor identity. Force
                # navigation to read the authorized active-run window rather
                # than treating a semantically retrieved subset as a complete
                # canonical structural scope.
                selected_scopes=(),
                reason=(
                    f"semantic_candidate_kind_relaxed_from_{mention.kind}:"
                    f"{relaxed.reason}"
                ),
                confidence=min(0.80, relaxed.confidence),
            )
        resolutions.append(exact)
    return plan.with_resolutions(resolutions)


def resolve_locator_plan_against_indexes(
    plan: LocatorPlan,
    indexes: Sequence[DocumentStructureIndex],
) -> LocatorPlan:
    """Resolve mentions against canonical, active-run-isolated indexes."""

    if not plan.mentions:
        return plan
    anchors = tuple(anchor for index in indexes for anchor in index.anchors)
    scopes_by_anchor_id = _scope_by_anchor_id(indexes)
    query_text = getattr(plan, "query_text", None)
    return plan.with_resolutions(
        _resolve_one(mention, anchors, scopes_by_anchor_id, query_text=query_text)
        for mention in plan.mentions
    )


async def resolve_locator_plan(
    plan: LocatorPlan,
    *,
    organization_id: str,
    bot_id: str,
    supabase: AsyncClient | None = None,
) -> LocatorPlan:
    """Resolve a plan in shadow mode without altering retrieval inputs."""

    if not plan.mentions:
        return plan
    indexes, metrics = await load_active_structure_indexes(
        organization_id=organization_id,
        bot_id=bot_id,
        supabase=supabase,
    )
    return resolve_locator_plan_against_indexes(
        replace(plan, index_metrics=metrics),
        indexes,
    )
