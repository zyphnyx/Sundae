"""Deterministic locator-guided navigation and evidence-group preservation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from enum import Enum
from typing import Awaitable, Callable

from supabase import AsyncClient

from app.core.config import get_settings
from app.services.evidence_slots import merge_slot_bindings
from app.services.rag_pipeline import RerankedResult
from app.services.vector_search import (
    ActiveParentPage,
    RetrievedParentChunk,
    fetch_active_parent_page,
)
from app.utils.context_budget import formatted_context_char_count
from app.utils.document_structure import (
    LocatorPlan,
    LocatorResolution,
    LocatorResolutionStatus,
    StructuralAnchor,
    StructuralEvidenceSlice,
    StructuralReasonCode,
    StructuralScope,
    build_document_structure_index,
    extract_structural_anchors,
    normalized_heading_key,
    starts_peer_or_higher_boundary,
)

logger = logging.getLogger(__name__)


class StructuralNavigationStatus(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    SUFFICIENT = "sufficient"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    UNRESOLVED = "unresolved"
    ACTIVE_RUN_MISMATCH = "active_run_mismatch"
    ANCHOR_MISSING = "anchor_missing"
    NON_CONTIGUOUS = "non_contiguous"
    BOUNDARY_NOT_FOUND = "boundary_not_found"
    HARD_CAP_REACHED = "hard_cap_reached"
    CONTEXT_TOO_BROAD = "context_too_broad"
    ERROR = "error"


@dataclass(frozen=True)
class StructuralEvidenceGroup:
    group_id: str
    resolution: LocatorResolution
    anchor: StructuralAnchor
    parent_chunks: tuple[RetrievedParentChunk, ...] = ()
    status: StructuralNavigationStatus = StructuralNavigationStatus.UNRESOLVED
    sufficient: bool = False
    contiguous: bool = False
    boundary_proven: bool = False
    boundary_reason: str = "unresolved"
    context_chars: int = 0
    scope: StructuralScope | None = None
    evidence_slices: tuple[StructuralEvidenceSlice, ...] = ()
    reason_code: StructuralReasonCode = StructuralReasonCode.EVIDENCE_INSUFFICIENT
    generation_strategy: str = "not_available"
    window_count: int = 0


@dataclass(frozen=True)
class StructuralNavigationResult:
    status: StructuralNavigationStatus
    groups: tuple[StructuralEvidenceGroup, ...] = ()
    parent_chunks: tuple[RetrievedParentChunk, ...] = ()
    required_group_ids: tuple[str, ...] = ()
    reason: str = "not_applicable"
    context_chars: int = 0
    context_budget_chars: int = 0
    reason_code: StructuralReasonCode = StructuralReasonCode.NOT_APPLICABLE
    generation_strategy: str = "not_applicable"
    window_count: int = 0


FetchPageFn = Callable[..., Awaitable[ActiveParentPage]]


def _parent_identity(parent: RetrievedParentChunk) -> tuple[str, ...]:
    if parent.structural_slice_id:
        return (
            "slice",
            parent.structural_slice_id,
            parent.document_id,
            parent.ingestion_run_id or "",
        )
    return ("parent", parent.id, parent.document_id, parent.ingestion_run_id or "")


def _source_parent_identity(
    parent: RetrievedParentChunk,
) -> tuple[str, str, str | None]:
    return (parent.id, parent.document_id, parent.ingestion_run_id)


def _ordered_unique(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _structural_parent(
    parent: RetrievedParentChunk,
    *,
    group_id: str,
    anchor: bool,
) -> RetrievedParentChunk:
    return replace(
        parent,
        evidence_provenance=(
            "structural_anchor" if anchor else "structural_expansion",
        ),
        structurally_required=True,
        structural_group_ids=(group_id,),
    )


def _merge_parent_metadata(
    existing: RetrievedParentChunk,
    incoming: RetrievedParentChunk,
) -> RetrievedParentChunk:
    provenance = _ordered_unique(
        list(existing.evidence_provenance) + list(incoming.evidence_provenance)
    )
    if "semantic" in provenance and any(
        item.startswith("structural_") for item in provenance
    ):
        provenance = _ordered_unique(
            [item for item in provenance if item != "semantic"] + ["both"]
        )
    group_ids = _ordered_unique(
        list(existing.structural_group_ids) + list(incoming.structural_group_ids)
    )
    evidence_slot_ids = _ordered_unique(
        list(existing.evidence_slot_ids) + list(incoming.evidence_slot_ids)
    )
    slot_evidence_bindings = merge_slot_bindings(
        existing.slot_evidence_bindings,
        incoming.slot_evidence_bindings,
    )

    # Keep semantic scores/children when present while retaining verified
    # structural identity and requirement metadata.
    base = incoming if "semantic" in incoming.evidence_provenance else existing
    structural = (
        existing if existing.structurally_required else incoming
    )
    return replace(
        base,
        document_name=base.document_name or structural.document_name,
        text=structural.text or base.text,
        page_start=structural.page_start,
        page_end=structural.page_end,
        ingestion_run_id=structural.ingestion_run_id or base.ingestion_run_id,
        evidence_provenance=provenance,
        structurally_required=(
            existing.structurally_required or incoming.structurally_required
        ),
        structural_group_ids=group_ids,
        structural_scope_id=(
            structural.structural_scope_id or base.structural_scope_id
        ),
        structural_slice_id=(
            structural.structural_slice_id or base.structural_slice_id
        ),
        source_start_offset=(
            structural.source_start_offset
            if structural.source_start_offset is not None
            else base.source_start_offset
        ),
        source_end_offset=(
            structural.source_end_offset
            if structural.source_end_offset is not None
            else base.source_end_offset
        ),
        evidence_slot_ids=evidence_slot_ids,
        slot_evidence_bindings=slot_evidence_bindings,
    )


def _slice_parent(
    item: StructuralEvidenceSlice,
    *,
    group_id: str,
    anchor_parent_id: str,
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=item.parent_id,
        document_id=item.document_id,
        ingestion_run_id=item.ingestion_run_id,
        document_name=item.document_name,
        chunk_index=item.chunk_index,
        text=item.text,
        page_start=item.page_start,
        page_end=item.page_end,
        retrieval_source="structural_scope",
        evidence_provenance=(
            "structural_anchor"
            if item.parent_id == anchor_parent_id
            else "structural_expansion",
        ),
        structurally_required=True,
        structural_group_ids=(group_id,),
        structural_scope_id=item.scope_id,
        structural_slice_id=item.slice_id,
        source_start_offset=item.start_offset,
        source_end_offset=item.end_offset,
    )


def _group_from_scope(
    resolution: LocatorResolution,
    scope: StructuralScope,
    *,
    group_id: str,
    context_budget_chars: int,
) -> StructuralEvidenceGroup:
    parents = tuple(
        _slice_parent(
            item,
            group_id=group_id,
            anchor_parent_id=scope.anchor.parent_id,
        )
        for item in scope.evidence_slices
    )
    context_chars = formatted_context_char_count([parent.text for parent in parents])
    if not scope.boundary_complete:
        return StructuralEvidenceGroup(
            group_id=group_id,
            resolution=resolution,
            anchor=scope.anchor,
            parent_chunks=parents,
            status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
            sufficient=False,
            contiguous=False,
            boundary_proven=False,
            boundary_reason=scope.span.boundary_reason,
            context_chars=context_chars,
            scope=scope,
            evidence_slices=scope.evidence_slices,
            reason_code=StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE,
            generation_strategy="not_available",
        )
    if not parents:
        return StructuralEvidenceGroup(
            group_id=group_id,
            resolution=resolution,
            anchor=scope.anchor,
            status=StructuralNavigationStatus.ANCHOR_MISSING,
            boundary_reason="canonical_scope_empty",
            scope=scope,
            reason_code=StructuralReasonCode.EVIDENCE_INSUFFICIENT,
        )
    multi_pass = context_chars > max(0, int(context_budget_chars))
    return StructuralEvidenceGroup(
        group_id=group_id,
        resolution=resolution,
        anchor=scope.anchor,
        parent_chunks=parents,
        status=StructuralNavigationStatus.SUFFICIENT,
        sufficient=True,
        contiguous=True,
        boundary_proven=True,
        boundary_reason=scope.span.boundary_reason,
        context_chars=context_chars,
        scope=scope,
        evidence_slices=scope.evidence_slices,
        reason_code=(
            StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS
            if multi_pass
            else StructuralReasonCode.STRUCTURE_FOUND
        ),
        generation_strategy="multi_pass" if multi_pass else "single_pass",
        window_count=1,
    )


async def _fetch_page(
    *,
    anchor: StructuralAnchor,
    start_chunk_index: int,
    limit: int,
    organization_id: str,
    bot_id: str,
    supabase: AsyncClient | None,
    fetch_page_fn: FetchPageFn | None,
) -> ActiveParentPage:
    if fetch_page_fn is not None:
        return await fetch_page_fn(
            anchor=anchor,
            start_chunk_index=start_chunk_index,
            limit=limit,
            organization_id=organization_id,
            bot_id=bot_id,
            supabase=supabase,
        )
    return await fetch_active_parent_page(
        document_id=anchor.document_id,
        ingestion_run_id=anchor.ingestion_run_id,
        organization_id=organization_id,
        bot_id=bot_id,
        start_chunk_index=start_chunk_index,
        limit=limit,
        supabase=supabase,
    )


def _page_failure_status(page: ActiveParentPage) -> StructuralNavigationStatus:
    if page.status == "active_run_mismatch":
        return StructuralNavigationStatus.ACTIVE_RUN_MISMATCH
    if page.status == "document_not_eligible":
        return StructuralNavigationStatus.NOT_FOUND
    return StructuralNavigationStatus.ERROR


def _failed_group(
    *,
    group_id: str,
    resolution: LocatorResolution,
    anchor: StructuralAnchor,
    status: StructuralNavigationStatus,
    reason: str,
) -> StructuralEvidenceGroup:
    reason_code = (
        StructuralReasonCode.ACTIVE_RUN_MISMATCH
        if status is StructuralNavigationStatus.ACTIVE_RUN_MISMATCH
        else StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE
        if status
        in {
            StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
            StructuralNavigationStatus.HARD_CAP_REACHED,
            StructuralNavigationStatus.NON_CONTIGUOUS,
        }
        else StructuralReasonCode.EVIDENCE_INSUFFICIENT
    )
    return StructuralEvidenceGroup(
        group_id=group_id,
        resolution=resolution,
        anchor=anchor,
        status=status,
        boundary_reason=reason,
        reason_code=reason_code,
    )


async def _navigate_one(
    resolution: LocatorResolution,
    anchor: StructuralAnchor,
    *,
    group_id: str,
    organization_id: str,
    bot_id: str,
    window_size: int,
    max_parents: int,
    supabase: AsyncClient | None,
    fetch_page_fn: FetchPageFn | None,
) -> StructuralEvidenceGroup:
    # Articles are leaf locators, but their body can continue into following
    # parent rows. Prove the next peer/higher boundary without widening to the
    # containing section. Named anchors have no reliable hierarchy, so their
    # containing parent remains the only provable span in V1.
    needs_boundary = anchor.kind in {"chapter", "section", "article"}
    collected: list[RetrievedParentChunk] = []
    next_index = anchor.chunk_index
    boundary_proven = not needs_boundary
    boundary_reason = "leaf_anchor" if not needs_boundary else "unresolved"

    while len(collected) < (max_parents if needs_boundary else 1):
        limit = min(
            window_size,
            (max_parents if needs_boundary else 1) - len(collected),
        )
        try:
            page = await _fetch_page(
                anchor=anchor,
                start_chunk_index=next_index,
                limit=limit,
                organization_id=organization_id,
                bot_id=bot_id,
                supabase=supabase,
                fetch_page_fn=fetch_page_fn,
            )
        except Exception as exc:
            logger.warning(
                "Structural navigation read failed (document=%s, run=%s): %s",
                anchor.document_id,
                anchor.ingestion_run_id,
                exc,
            )
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.ERROR,
                reason="parent_page_error",
            )
        if page.status != "ok":
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=_page_failure_status(page),
                reason=page.status,
            )

        page_parents = list(page.parents)
        if any(
            parent.document_id != anchor.document_id
            or parent.ingestion_run_id != anchor.ingestion_run_id
            for parent in page_parents
        ):
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.ACTIVE_RUN_MISMATCH,
                reason="parent_identity_mismatch",
            )

        if not collected:
            anchor_positions = [
                index
                for index, parent in enumerate(page_parents)
                if parent.id == anchor.parent_id
            ]
            if not anchor_positions:
                return _failed_group(
                    group_id=group_id,
                    resolution=resolution,
                    anchor=anchor,
                    status=StructuralNavigationStatus.ANCHOR_MISSING,
                    reason="anchor_parent_missing",
                )
            page_parents = page_parents[anchor_positions[0] :]

        stopped_at_boundary = False
        for parent in page_parents:
            if (
                needs_boundary
                and collected
                and starts_peer_or_higher_boundary(
                    parent.text,
                    current_kind=anchor.kind,
                    current_ordinal=anchor.ordinal,
                )
            ):
                boundary_proven = True
                boundary_reason = "peer_or_higher_heading"
                stopped_at_boundary = True
                break
            if collected and parent.chunk_index != collected[-1].chunk_index + 1:
                return _failed_group(
                    group_id=group_id,
                    resolution=resolution,
                    anchor=anchor,
                    status=StructuralNavigationStatus.NON_CONTIGUOUS,
                    reason="chunk_index_gap",
                )
            collected.append(
                _structural_parent(
                    parent,
                    group_id=group_id,
                    anchor=parent.id == anchor.parent_id,
                )
            )
            if not needs_boundary:
                break

        if stopped_at_boundary or not needs_boundary:
            break
        if page.reached_document_end:
            boundary_proven = True
            boundary_reason = "document_end"
            break
        if not page_parents:
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
                reason="empty_navigation_window",
            )
        next_index = page_parents[-1].chunk_index + 1

    if not collected:
        return _failed_group(
            group_id=group_id,
            resolution=resolution,
            anchor=anchor,
            status=StructuralNavigationStatus.ANCHOR_MISSING,
            reason="anchor_parent_missing",
        )
    if needs_boundary and not boundary_proven:
        return _failed_group(
            group_id=group_id,
            resolution=resolution,
            anchor=anchor,
            status=StructuralNavigationStatus.HARD_CAP_REACHED,
            reason="structural_parent_cap_reached",
        )

    if not needs_boundary and boundary_reason == "leaf_anchor" and not page.reached_document_end:
        # A named/ordinal anchor has no reliable hierarchy level to bound
        # against (see the comment at the top of this function), so its
        # single collected window is only provably complete when nothing
        # contiguous follows. Otherwise this would silently accept a
        # heading captured separately from its own body -- the reachable
        # F06 gap. Prove completeness by
        # confirming either the document actually ends here, or the very
        # next contiguous content visibly starts some other heading (of any
        # kind -- a natural break, even without a known hierarchy level).
        # If neither is provable, fail closed instead of guessing.
        boundary_confirmed = False
        try:
            peek = await _fetch_page(
                anchor=anchor,
                start_chunk_index=collected[-1].chunk_index + 1,
                limit=1,
                organization_id=organization_id,
                bot_id=bot_id,
                supabase=supabase,
                fetch_page_fn=fetch_page_fn,
            )
        except Exception as exc:
            logger.warning(
                "Structural navigation boundary peek failed "
                "(document=%s, run=%s): %s",
                anchor.document_id,
                anchor.ingestion_run_id,
                exc,
            )
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.ERROR,
                reason="parent_page_error",
            )
        if peek.status != "ok":
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=_page_failure_status(peek),
                reason=peek.status,
            )
        next_parents = list(peek.parents)
        if not next_parents:
            boundary_confirmed = peek.reached_document_end
            if boundary_confirmed:
                boundary_reason = "document_end"
        elif (
            next_parents[0].document_id != anchor.document_id
            or next_parents[0].ingestion_run_id != anchor.ingestion_run_id
        ):
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.ACTIVE_RUN_MISMATCH,
                reason="parent_identity_mismatch",
            )
        elif next_parents[0].chunk_index != collected[-1].chunk_index + 1:
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.NON_CONTIGUOUS,
                reason="chunk_index_gap",
            )
        else:
            leading_line = next(
                (line.strip() for line in next_parents[0].text.splitlines() if line.strip()),
                "",
            )
            headings = extract_structural_anchors(
                leading_line, document_id=anchor.document_id,
                ingestion_run_id=anchor.ingestion_run_id,
                parent_id=next_parents[0].id, chunk_index=next_parents[0].chunk_index,
            )
            if len(headings) == 1:
                heading = headings[0]
                old_title = normalized_heading_key(anchor.title)
                new_title = normalized_heading_key(heading.title)
                repeated_ordinal = bool(anchor.ordinal and heading.ordinal == anchor.ordinal)
                repeated_title = bool(old_title and new_title and (
                    old_title.startswith(new_title) or new_title.startswith(old_title)
                ))
                if new_title and not repeated_ordinal and not repeated_title:
                    boundary_confirmed = True
                    boundary_reason = "unrelated_heading_follows"
        if not boundary_confirmed:
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.BOUNDARY_NOT_FOUND,
                reason="named_or_ordinal_anchor_boundary_unprovable",
            )

    # Candidate-parent recovery deliberately discards its partial canonical
    # scope before reading the authorized active-run window.  Now that this
    # window has passed the run, contiguity, and boundary checks above, rebuild
    # the same source-owned slices used by ordinary structural navigation.
    # Keeping this after sufficiency proof prevents an incomplete window from
    # acquiring authoritative slice identity.
    recovered_index = build_document_structure_index(collected)
    recovered_scope = next(
        (
            scope
            for scope in recovered_index.scopes
            if scope.anchor.anchor_id == anchor.anchor_id
        ),
        None,
    )
    if recovered_scope is None:
        return _failed_group(
            group_id=group_id,
            resolution=resolution,
            anchor=anchor,
            status=StructuralNavigationStatus.ANCHOR_MISSING,
            reason="recovered_scope_anchor_missing",
        )
    source_parent_by_id = {parent.id: parent for parent in collected}
    recovered_parents_list: list[RetrievedParentChunk] = []
    for item in recovered_scope.evidence_slices:
        recovered_parent = _slice_parent(
            item,
            group_id=group_id,
            anchor_parent_id=anchor.parent_id,
        )
        source_parent = source_parent_by_id[item.parent_id]
        source_span = source_parent.text[item.start_offset:item.end_offset]
        local_start = source_span.find(item.text)
        if local_start < 0:
            return _failed_group(
                group_id=group_id,
                resolution=resolution,
                anchor=anchor,
                status=StructuralNavigationStatus.ERROR,
                reason="recovered_slice_offset_mismatch",
            )
        exact_start = item.start_offset + local_start
        provenance = recovered_parent.evidence_provenance
        if "kind_relaxed" in resolution.reason:
            provenance = (*provenance, "locator_kind_relaxed")
        recovered_parents_list.append(replace(
            recovered_parent,
            evidence_provenance=provenance,
            source_start_offset=exact_start,
            source_end_offset=exact_start + len(item.text),
        ))
    recovered_parents = tuple(recovered_parents_list)
    if not recovered_parents:
        return _failed_group(
            group_id=group_id,
            resolution=resolution,
            anchor=anchor,
            status=StructuralNavigationStatus.ANCHOR_MISSING,
            reason="recovered_scope_empty",
        )

    return StructuralEvidenceGroup(
        group_id=group_id,
        resolution=resolution,
        anchor=anchor,
        parent_chunks=recovered_parents,
        status=StructuralNavigationStatus.SUFFICIENT,
        sufficient=True,
        contiguous=True,
        boundary_proven=boundary_proven,
        boundary_reason=boundary_reason,
        context_chars=formatted_context_char_count(
            [parent.text for parent in recovered_parents]
        ),
        scope=recovered_scope,
        evidence_slices=recovered_scope.evidence_slices,
        reason_code=StructuralReasonCode.STRUCTURE_FOUND,
        generation_strategy="single_pass",
        window_count=1,
    )


def _nonresolved_result(
    plan: LocatorPlan,
    *,
    context_budget_chars: int,
) -> StructuralNavigationResult | None:
    mapping = {
        LocatorResolutionStatus.NOT_APPLICABLE: StructuralNavigationStatus.NOT_APPLICABLE,
        LocatorResolutionStatus.AMBIGUOUS: StructuralNavigationStatus.AMBIGUOUS,
        LocatorResolutionStatus.NOT_FOUND: StructuralNavigationStatus.NOT_FOUND,
        LocatorResolutionStatus.UNRESOLVED: StructuralNavigationStatus.UNRESOLVED,
        LocatorResolutionStatus.ERROR: StructuralNavigationStatus.ERROR,
    }
    reason_codes = {
        LocatorResolutionStatus.NOT_APPLICABLE: StructuralReasonCode.NOT_APPLICABLE,
        LocatorResolutionStatus.AMBIGUOUS: StructuralReasonCode.LOCATOR_AMBIGUOUS,
        LocatorResolutionStatus.NOT_FOUND: StructuralReasonCode.LOCATOR_NOT_FOUND,
        LocatorResolutionStatus.UNRESOLVED: StructuralReasonCode.EVIDENCE_INSUFFICIENT,
        LocatorResolutionStatus.ERROR: StructuralReasonCode.ERROR,
    }
    status = mapping.get(plan.status)
    if status is None:
        return None
    return StructuralNavigationResult(
        status=status,
        reason=f"locator_{status.value}",
        context_budget_chars=context_budget_chars,
        reason_code=reason_codes[plan.status],
    )


async def navigate_locator_plan(
    plan: LocatorPlan,
    *,
    organization_id: str,
    bot_id: str,
    context_budget_chars: int,
    window_size: int | None = None,
    max_parents: int | None = None,
    supabase: AsyncClient | None = None,
    fetch_page_fn: FetchPageFn | None = None,
) -> StructuralNavigationResult:
    """Navigate every resolved locator and prove deterministic sufficiency."""

    nonresolved = _nonresolved_result(
        plan,
        context_budget_chars=context_budget_chars,
    )
    if nonresolved is not None:
        return nonresolved

    settings = get_settings()
    page_size = max(1, int(window_size or settings.rag_structural_window_size))
    hard_cap = max(1, int(max_parents or settings.rag_structural_max_parents))
    groups: list[StructuralEvidenceGroup] = []
    for index, resolution in enumerate(plan.resolutions):
        if (
            resolution.status is not LocatorResolutionStatus.RESOLVED
            or len(resolution.selected) != 1
        ):
            return StructuralNavigationResult(
                status=StructuralNavigationStatus.UNRESOLVED,
                groups=tuple(groups),
                reason="resolved_locator_has_no_unique_anchor",
                context_budget_chars=context_budget_chars,
            )
        anchor = resolution.selected[0]
        group_id = (
            f"locator:{index}:{anchor.document_id}:"
            f"{anchor.ingestion_run_id}:{anchor.parent_id}"
        )
        if len(resolution.selected_scopes) == 1:
            group = _group_from_scope(
                resolution,
                resolution.selected_scopes[0],
                group_id=group_id,
                context_budget_chars=context_budget_chars,
            )
        else:
            # Compatibility for externally constructed plans. Production
            # resolver results always carry the canonical scope.
            group = await _navigate_one(
                resolution,
                anchor,
                group_id=group_id,
                organization_id=organization_id,
                bot_id=bot_id,
                window_size=page_size,
                max_parents=hard_cap,
                supabase=supabase,
                fetch_page_fn=fetch_page_fn,
            )
        groups.append(group)
        if not group.sufficient:
            return StructuralNavigationResult(
                status=group.status,
                groups=tuple(groups),
                reason=group.boundary_reason,
                context_budget_chars=context_budget_chars,
                reason_code=group.reason_code,
                generation_strategy=group.generation_strategy,
                window_count=group.window_count,
            )

    deduplicated: list[RetrievedParentChunk] = []
    positions: dict[tuple[str, ...], int] = {}
    for group in groups:
        for parent in group.parent_chunks:
            identity = _parent_identity(parent)
            if identity in positions:
                position = positions[identity]
                deduplicated[position] = _merge_parent_metadata(
                    deduplicated[position],
                    parent,
                )
            else:
                positions[identity] = len(deduplicated)
                deduplicated.append(parent)

    required_chars = formatted_context_char_count(
        [parent.text for parent in deduplicated]
    )
    multi_pass = required_chars > max(0, int(context_budget_chars))
    reason_code = (
        StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS
        if multi_pass
        else StructuralReasonCode.STRUCTURE_FOUND
    )

    return StructuralNavigationResult(
        status=StructuralNavigationStatus.SUFFICIENT,
        groups=tuple(groups),
        parent_chunks=tuple(deduplicated),
        required_group_ids=tuple(group.group_id for group in groups),
        reason=(
            "canonical_scope_requires_multi_pass"
            if multi_pass
            else "all_locator_groups_sufficient"
        ),
        context_chars=required_chars,
        context_budget_chars=context_budget_chars,
        reason_code=reason_code,
        generation_strategy="multi_pass" if multi_pass else "single_pass",
        window_count=max(
            1,
            sum(
                max(
                    1,
                    (group.context_chars + max(1, context_budget_chars) - 1)
                    // max(1, context_budget_chars),
                )
                for group in groups
            ),
        ),
    )


def apply_context_budget(
    result: RerankedResult,
    *,
    context_budget_chars: int,
) -> RerankedResult:
    """Apply a complete-parent prefix budget with an observable outcome."""

    budget = max(0, int(context_budget_chars))
    selected: list[RetrievedParentChunk] = []
    trimmed = False
    for parent in result.parent_chunks:
        candidate = selected + [parent]
        if formatted_context_char_count([item.text for item in candidate]) <= budget:
            selected.append(parent)
            continue
        if parent.structurally_required:
            return replace(
                result,
                parent_chunks=list(result.parent_chunks),
                surviving_texts=[item.text for item in result.parent_chunks],
                decision="structural_multi_pass_required",
                structural_reason_code=(
                    StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS.value
                ),
                structural_generation_strategy="multi_pass",
                context_budget_status="structural_multi_pass",
                context_chars_used=formatted_context_char_count(
                    [item.text for item in result.parent_chunks]
                ),
                context_budget_chars=budget,
            )
        trimmed = True
        break

    return replace(
        result,
        parent_chunks=selected,
        surviving_texts=[parent.text for parent in selected],
        context_budget_status="semantic_trimmed" if trimmed else "within_budget",
        context_chars_used=formatted_context_char_count(
            [parent.text for parent in selected]
        ),
        context_budget_chars=budget,
    )


def merge_structural_evidence(
    semantic: RerankedResult,
    navigation: StructuralNavigationResult,
    *,
    context_budget_chars: int,
) -> RerankedResult:
    """Merge required groups before optional semantic evidence by run identity."""

    if navigation.status is not StructuralNavigationStatus.SUFFICIENT:
        budgeted = apply_context_budget(
            semantic,
            context_budget_chars=context_budget_chars,
        )
        return replace(
            budgeted,
            decision=(
                budgeted.decision
                if budgeted.parent_chunks
                else f"locator_{navigation.status.value}"
            ),
            evidence_count=len(budgeted.parent_chunks),
            structural_navigation_status=navigation.status.value,
            structural_reason_code=navigation.reason_code.value,
            structural_generation_strategy=navigation.generation_strategy,
            structural_window_count=navigation.window_count,
            comparison_trace=semantic.comparison_trace,
            slot_acquisition_trace=semantic.slot_acquisition_trace,
            structural_recovery_status=semantic.structural_recovery_status,
            structural_recovery_reason=semantic.structural_recovery_reason,
            context_budget_status=(
                "structural_too_broad"
                if navigation.status is StructuralNavigationStatus.CONTEXT_TOO_BROAD
                and not budgeted.parent_chunks
                else budgeted.context_budget_status
            ),
            context_budget_chars=max(0, int(context_budget_chars)),
        )

    merged = list(navigation.parent_chunks)
    positions = {
        _parent_identity(parent): index for index, parent in enumerate(merged)
    }
    semantic_trimmed = False
    for parent in semantic.parent_chunks:
        identity = _parent_identity(parent)
        if identity in positions:
            position = positions[identity]
            merged[position] = _merge_parent_metadata(merged[position], parent)
            continue
        source_matches = [
            index
            for index, structural_parent in enumerate(merged)
            if structural_parent.structurally_required
            and _source_parent_identity(structural_parent)
            == _source_parent_identity(parent)
        ]
        if source_matches:
            for position in source_matches:
                merged[position] = _merge_parent_metadata(
                    merged[position],
                    parent,
                )
            continue
        candidate = merged + [parent]
        if formatted_context_char_count([item.text for item in candidate]) > max(
            0, int(context_budget_chars)
        ):
            semantic_trimmed = True
            break
        positions[identity] = len(merged)
        merged.append(parent)

    decision = (
        "semantic_structural_merged"
        if semantic.parent_chunks
        else "locator_structural_evidence"
    )
    return RerankedResult(
        parent_chunks=merged,
        surviving_texts=[parent.text for parent in merged],
        decision=decision,
        retrieval_count=semantic.retrieval_count,
        evidence_count=len(merged),
        required_evidence_group_ids=navigation.required_group_ids,
        structural_navigation_status=navigation.status.value,
        structural_reason_code=navigation.reason_code.value,
        structural_generation_strategy=navigation.generation_strategy,
        structural_window_count=navigation.window_count,
        comparison_trace=semantic.comparison_trace,
        slot_acquisition_trace=semantic.slot_acquisition_trace,
        structural_recovery_status=semantic.structural_recovery_status,
        structural_recovery_reason=semantic.structural_recovery_reason,
        context_budget_status=(
            "structural_multi_pass"
            if navigation.generation_strategy == "multi_pass"
            else "semantic_trimmed"
            if semantic_trimmed
            else "within_budget"
        ),
        context_chars_used=formatted_context_char_count(
            [parent.text for parent in merged]
        ),
        context_budget_chars=max(0, int(context_budget_chars)),
    )
