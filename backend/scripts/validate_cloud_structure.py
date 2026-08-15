"""Read-only system sweep for canonical structural retrieval and answering.

The script discovers structure from the active ingestion run.  It never
inserts, updates, deletes, invokes ingestion, or changes rollout settings.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Iterable

from app.core.database import get_supabase, init_supabase
from app.services.answer_acceptance import (
    AnswerAcceptance,
    AnswerAcceptanceStatus,
    failed_answer_acceptance,
)
from app.services.citation_utils import (
    GroundedAnswerFinalization,
    GroundedAnswerStrategy,
    extract_citations,
    finalize_grounded_answer_detailed,
)
from app.services.grounded_answer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    SOURCE_QUALITY_DEGRADED_MESSAGE,
    SOURCE_QUALITY_WARNING,
    execute_grounded_turn,
)
from app.services.llm_generator import NO_EVIDENCE_MESSAGE, generate_response
from app.services.locator_navigation import (
    StructuralNavigationStatus,
    navigate_locator_plan,
)
from app.services.locator_resolver import (
    load_active_structure_indexes,
    resolve_locator_plan_against_indexes,
)
from app.services.query_orchestrator import build_query_plan
from app.utils.document_structure import (
    DocumentStructureIndex,
    StructuralAnchor,
    StructuralReasonCode,
    StructuralScope,
)
from app.utils.query_intent import QueryIntent


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--active-run-id")
    parser.add_argument("--bot-id")
    parser.add_argument("--output")
    parser.add_argument("--generation-timeout", type=float, default=300.0)
    parser.add_argument("--max-dynamic-comparisons", type=int, default=4)
    parser.add_argument("--max-dynamic-facts", type=int, default=3)
    parser.add_argument(
        "--skip-semantic-controls",
        action="store_true",
        help="Skip ordinary semantic controls; structural Cloud reads still run.",
    )
    return parser.parse_args()


def _acceptance_fields(acceptance: AnswerAcceptance) -> dict[str, Any]:
    """Expose every release dimension without collapsing them into PASS."""

    return acceptance.to_dict()


def _render_final_answer(finalized: GroundedAnswerFinalization) -> str:
    """Render validation output exactly like the production fail-closed policy."""

    if finalized.answer is not None:
        if (
            finalized.acceptance is not None
            and finalized.acceptance.status is AnswerAcceptanceStatus.DEGRADED
        ):
            return f"{SOURCE_QUALITY_WARNING}\n{finalized.answer}"
        return finalized.answer
    if finalized.strategy is GroundedAnswerStrategy.SOURCE_QUALITY_DEGRADED:
        return SOURCE_QUALITY_DEGRADED_MESSAGE
    if finalized.strategy is GroundedAnswerStrategy.INSUFFICIENT_EVIDENCE:
        return INSUFFICIENT_EVIDENCE_MESSAGE
    return NO_EVIDENCE_MESSAGE


def _status_counts(results: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = {"pass": 0, "degraded": 0, "fail": 0}
    for result in results:
        status = str(result.get("status") or "fail")
        counts[status if status in counts else "fail"] += 1
    return counts


def _citation_list(answer: str) -> list[int]:
    """Return stable, JSON-safe citation identifiers for release artifacts."""

    return sorted(extract_citations(answer))


async def _load_document(document_id: str) -> dict[str, Any]:
    response = await (
        get_supabase()
        .table("documents")
        .select(
            "id,name,organization_id,bot_ids,status,active_ingestion_run_id"
        )
        .eq("id", document_id)
        .limit(1)
    ).execute()
    rows = response.data or []
    if not rows:
        raise RuntimeError(f"Document {document_id} was not found.")
    return rows[0]


def _anchor_marker(anchor: StructuralAnchor) -> str:
    raw = anchor.raw_heading.casefold()
    ordinal = anchor.ordinal or ""
    if anchor.kind == "article":
        return f"ข้อ {ordinal}" if "ข้อ" in raw else f"Article {ordinal}"
    if anchor.kind == "chapter":
        return f"บทที่ {ordinal}" if "บท" in raw else f"Chapter {ordinal}"
    if anchor.kind == "section":
        if "ส่วน" in raw:
            return f"ส่วนที่ {ordinal}"
        if "หมวด" in raw or "ทมวด" in raw:
            return f"หมวดที่ {ordinal}"
        if raw.startswith("part"):
            return f"Part {ordinal}"
        return f"Section {ordinal}"
    return f'หัวข้อ "{anchor.title or anchor.raw_heading}"'


def _container_scopes(index: DocumentStructureIndex) -> list[StructuralScope]:
    return [scope for scope in index.scopes if scope.anchor.kind != "article"]


def _scope_children(
    index: DocumentStructureIndex,
    scope: StructuralScope,
) -> list[StructuralAnchor]:
    children = set(scope.child_anchor_ids)
    return [
        anchor
        for anchor in index.anchors
        if anchor.anchor_id in children and anchor.kind == "article"
    ]


def _sample_first_middle_last(values: list[StructuralAnchor]) -> list[StructuralAnchor]:
    if not values:
        return []
    indexes = (0, len(values) // 2, len(values) - 1)
    return [
        next(value for value in values if value.anchor_id == anchor_id)
        for anchor_id in dict.fromkeys(values[index].anchor_id for index in indexes)
    ]


async def _structural_operation(
    query: str,
    *,
    index: DocumentStructureIndex,
    organization_id: str,
    bot_id: str,
    timeout: float,
) -> dict[str, Any]:
    started_at = perf_counter()
    plan = build_query_plan(query)
    resolved = resolve_locator_plan_against_indexes(plan.locator_plan, (index,))
    resolution_seconds = perf_counter() - started_at
    navigation_started_at = perf_counter()
    navigation = await navigate_locator_plan(
        resolved,
        organization_id=organization_id,
        bot_id=bot_id,
        context_budget_chars=32_000,
    )
    navigation_seconds = perf_counter() - navigation_started_at
    sources = list(navigation.parent_chunks)
    texts = [source.text for source in sources]
    generation_started_at = perf_counter()
    raw_answer = ""
    final_answer: str | None = None
    final_strategy: str | None = None
    rejection_reason: str | None = None
    acceptance = failed_answer_acceptance("structural_navigation_not_sufficient")
    if navigation.status is StructuralNavigationStatus.SUFFICIENT:
        raw_answer = await generate_response(
            user_query=query,
            retrieved_contexts=texts,
            retrieved_sources=sources,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
            context_max_chars=navigation.context_budget_chars,
            timeout=timeout,
        )
        finalized = finalize_grounded_answer_detailed(
            raw_answer,
            texts,
            source_metadata=sources,
            query_text=query,
            query_intent=plan.effective_intent,
            answer_contract=plan.answer_contract,
            answer_spec=plan.answer_spec,
        )
        final_answer = _render_final_answer(finalized)
        final_strategy = finalized.strategy.value
        rejection_reason = finalized.rejection_reason
        acceptance = finalized.acceptance or failed_answer_acceptance(
            finalized.rejection_reason or "answer_acceptance_missing"
        )
    elif navigation.reason_code in {
        StructuralReasonCode.STRUCTURE_FOUND,
        StructuralReasonCode.STRUCTURE_TOO_LARGE_FOR_SINGLE_PASS,
        StructuralReasonCode.STRUCTURE_BOUNDARY_INCOMPLETE,
    }:
        rejection_reason = navigation.reason_code.value
        acceptance = failed_answer_acceptance(rejection_reason)
    generation_seconds = perf_counter() - generation_started_at
    passed = bool(
        navigation.status is StructuralNavigationStatus.SUFFICIENT
        and acceptance.status is AnswerAcceptanceStatus.PASS
    )
    acceptance_fields = _acceptance_fields(acceptance)
    return {
        "query": query,
        "operation": plan.answer_spec.operation,
        "answer_contract": plan.answer_contract.value,
        "locator_status": resolved.status.value,
        "resolution_count": len(resolved.resolutions),
        "navigation_status": navigation.status.value,
        "reason_code": navigation.reason_code.value,
        "generation_strategy": navigation.generation_strategy,
        "window_count": navigation.window_count,
        "context_chars": navigation.context_chars,
        "context_budget_chars": navigation.context_budget_chars,
        "group_count": len(navigation.groups),
        "group_coverage": [
            {
                "group_id": group.group_id,
                "scope_id": group.scope.scope_id if group.scope else None,
                "sufficient": group.sufficient,
                "boundary_proven": group.boundary_proven,
                "slice_count": len(group.evidence_slices),
                "chars": group.context_chars,
            }
            for group in navigation.groups
        ],
        "evidence_ids": [
            source.structural_slice_id or source.id for source in sources
        ],
        "evidence_pages": [
            [source.page_start, source.page_end] for source in sources
        ],
        "evidence_scope": {
            "resolved_scope_ids": [
                scope.scope_id
                for resolution in resolved.resolutions
                for scope in resolution.selected_scopes
            ],
            "group_ids": [group.group_id for group in navigation.groups],
            "context_chars": navigation.context_chars,
            "context_budget_chars": navigation.context_budget_chars,
        },
        "raw_answer": raw_answer,
        "final_answer": final_answer,
        "final_strategy": final_strategy,
        "citations": _citation_list(final_answer or ""),
        "rejection_reason": acceptance.failure_reason or rejection_reason,
        **acceptance_fields,
        "passed": passed,
        "latency_seconds": {
            "resolution": resolution_seconds,
            "navigation": navigation_seconds,
            "generation": generation_seconds,
            "total": perf_counter() - started_at,
        },
        "failure_evidence": (
            None
            if passed
            else {
                "raw_answer": raw_answer,
                "source_previews": [source.text[:1_000] for source in sources],
                "acceptance": acceptance_fields,
            }
        ),
    }


def _dynamic_comparison_pairs(
    index: DocumentStructureIndex,
    containers: Iterable[StructuralScope],
    *,
    limit: int,
) -> list[tuple[StructuralAnchor, StructuralAnchor, str]]:
    candidates: list[tuple[int, StructuralAnchor, StructuralAnchor, str]] = []
    seen: set[tuple[str, str]] = set()
    for scope in containers:
        leaves = _scope_children(index, scope)
        for position, (left, right) in enumerate(zip(leaves, leaves[1:])):
            key = (left.anchor_id, right.anchor_id)
            if key in seen:
                continue
            seen.add(key)
            cross_parent = left.parent_id != right.parent_id
            boundary_pair = position == 0 or position == len(leaves) - 2
            category = (
                "cross_parent"
                if cross_parent
                else "container_boundary"
                if boundary_pair
                else "adjacent"
            )
            priority = 0 if cross_parent else 1 if boundary_pair else 2
            candidates.append((priority, left, right, category))
    candidates.sort(key=lambda item: (item[0], item[1].source_order))
    return [(left, right, category) for _, left, right, category in candidates[:limit]]


_QUOTED_DEFINITION_RE = re.compile(
    r"[\"“](?P<term>[^\"”\n]{2,60})[\"”]\s*หมายถึง",
    re.IGNORECASE,
)


def _dynamic_fact_probes(
    index: DocumentStructureIndex,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Discover ordinary FACT_QA probes from source-owned definitions.

    The probe and its provenance are derived from the active text.  No answer
    value, clause number, target document, or release-control query is encoded
    here.
    """

    if limit <= 0:
        return []
    probes: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    for scope in index.scopes:
        for evidence_slice in scope.evidence_slices:
            for match in _QUOTED_DEFINITION_RE.finditer(evidence_slice.text):
                term = " ".join(match.group("term").split()).strip(" :;,.()")
                normalized = term.casefold()
                if not term or normalized in seen_terms:
                    continue
                query = f"{term} หมายถึงอะไร"
                plan = build_query_plan(query)
                if plan.effective_intent is not QueryIntent.FACT_QA:
                    continue
                seen_terms.add(normalized)
                probes.append(
                    {
                        "query": query,
                        "discovery": {
                            "kind": "quoted_definition",
                            "term": term,
                            "scope_id": scope.scope_id,
                            "structural_slice_id": evidence_slice.slice_id,
                            "page": [
                                evidence_slice.page_start,
                                evidence_slice.page_end,
                            ],
                            "source_preview": evidence_slice.text[
                                max(0, match.start() - 120):match.end() + 240
                            ],
                        },
                    }
                )
                if len(probes) >= max(0, limit):
                    return probes
    return probes


async def _semantic_control(
    query: str,
    *,
    organization_id: str,
    bot_id: str,
) -> dict[str, Any]:
    started_at = perf_counter()
    result = await execute_grounded_turn(
        user_query=query,
        organization_id=organization_id,
        bot_id=bot_id,
        load_history=False,
    )
    acceptance = result.answer_acceptance or failed_answer_acceptance(
        result.answer_rejection_reason or "answer_acceptance_missing"
    )
    evidence = list(result.planned.rag_result.parent_chunks)
    acceptance_fields = _acceptance_fields(acceptance)
    passed = acceptance.status is AnswerAcceptanceStatus.PASS
    return {
        "query": query,
        "operation": result.planned.plan.answer_spec.operation,
        "answer_contract": result.planned.plan.answer_contract.value,
        "final_answer": result.answer,
        "final_strategy": result.answer_strategy.value,
        "rejection_reason": (
            acceptance.failure_reason or result.answer_rejection_reason
        ),
        "evidence_ids": [item.id for item in evidence],
        "evidence_pages": [[item.page_start, item.page_end] for item in evidence],
        "evidence_scope": {
            "retrieval_decision": result.planned.rag_result.decision,
            "retrieval_count": result.planned.rag_result.retrieval_count,
            "evidence_count": result.planned.rag_result.evidence_count,
        },
        "citations": _citation_list(result.answer),
        **acceptance_fields,
        "passed": passed,
        "latency_seconds": perf_counter() - started_at,
        "failure_evidence": (
            None
            if passed
            else {
                "answer": result.answer,
                "source_previews": [item.text[:1_000] for item in evidence],
                "acceptance": acceptance_fields,
            }
        ),
    }


async def _run(args: argparse.Namespace) -> int:
    await init_supabase()
    document = await _load_document(args.document_id)
    active_run_id = str(document.get("active_ingestion_run_id") or "")
    if not active_run_id:
        raise RuntimeError("Target document has no active ingestion run.")
    if args.active_run_id and active_run_id != args.active_run_id:
        raise RuntimeError(
            f"Active run mismatch: expected {args.active_run_id}, found {active_run_id}."
        )
    bot_ids = list(document.get("bot_ids") or [])
    bot_id = args.bot_id or (bot_ids[0] if bot_ids else None)
    if not bot_id:
        raise RuntimeError("Target document is not linked to a bot.")
    organization_id = str(document["organization_id"])

    indexes, index_metrics = await load_active_structure_indexes(
        organization_id=organization_id,
        bot_id=bot_id,
    )
    index = next(
        (
            candidate
            for candidate in indexes
            if candidate.document_id == args.document_id
            and candidate.ingestion_run_id == active_run_id
        ),
        None,
    )
    if index is None:
        raise RuntimeError("Active-run structure index was not built for target document.")

    containers = _container_scopes(index)
    container_results: list[dict[str, Any]] = []
    for scope in containers:
        operation = await _structural_operation(
            f"สรุป{_anchor_marker(scope.anchor)}",
            index=index,
            organization_id=organization_id,
            bot_id=bot_id,
            timeout=args.generation_timeout,
        )
        container_results.append(
            {
                "scope_id": scope.scope_id,
                "heading": scope.anchor.raw_heading,
                "kind": scope.anchor.kind,
                "ordinal": scope.anchor.ordinal,
                "start": {
                    "parent_id": scope.span.start_parent_id,
                    "chunk_index": scope.span.start_chunk_index,
                    "offset": scope.span.start_offset,
                },
                "end": {
                    "parent_id": scope.span.end_parent_id,
                    "chunk_index": scope.span.end_chunk_index,
                    "offset": scope.span.end_offset,
                    "reason": scope.span.boundary_reason,
                },
                "pages": [scope.span.page_start, scope.span.page_end],
                "parent_count": scope.parent_count,
                "slice_count": len(scope.evidence_slices),
                "chars": scope.char_count,
                "boundary_complete": scope.boundary_complete,
                "continuation_heading_count": scope.anchor.continuation_count,
                "operation": operation,
            }
        )

    leaf_results: list[dict[str, Any]] = []
    sampled_leaf_ids: set[str] = set()
    for scope in containers:
        for leaf in _sample_first_middle_last(_scope_children(index, scope)):
            if leaf.anchor_id in sampled_leaf_ids:
                continue
            sampled_leaf_ids.add(leaf.anchor_id)
            result = await _structural_operation(
                f"{_anchor_marker(leaf)} เขียนว่าอย่างไร",
                index=index,
                organization_id=organization_id,
                bot_id=bot_id,
                timeout=args.generation_timeout,
            )
            leaf_results.append(
                {
                    "container_scope_id": scope.scope_id,
                    "anchor_id": leaf.anchor_id,
                    "heading": leaf.raw_heading,
                    "position_sample": "first_middle_or_last",
                    "cross_parent_scope": (
                        result["group_coverage"][0]["slice_count"] > 1
                        if result["group_coverage"]
                        else False
                    ),
                    "operation": result,
                }
            )

    comparison_results: list[dict[str, Any]] = []
    for left, right, category in _dynamic_comparison_pairs(
        index,
        containers,
        limit=max(0, args.max_dynamic_comparisons),
    ):
        query = f"เปรียบเทียบ{_anchor_marker(left)}กับ{_anchor_marker(right)}"
        comparison_results.append(
            {
                "category": category,
                "left_anchor_id": left.anchor_id,
                "right_anchor_id": right.anchor_id,
                "operation": await _structural_operation(
                    query,
                    index=index,
                    organization_id=organization_id,
                    bot_id=bot_id,
                    timeout=args.generation_timeout,
                ),
            }
        )

    dynamic_fact_results: list[dict[str, Any]] = []
    for probe in _dynamic_fact_probes(index, limit=args.max_dynamic_facts):
        dynamic_fact_results.append(
            {
                "discovery": probe["discovery"],
                "operation": await _semantic_control(
                    str(probe["query"]),
                    organization_id=organization_id,
                    bot_id=bot_id,
                ),
            }
        )

    regression_queries = [
        "สรุปหมวดที่ 3",
        "เปรียบเทียบข้อ 10 กับข้อ 11",
        "ข้อ 31 เขียนว่ายังไงบ้าง",
    ]
    regression_controls = [
        await _structural_operation(
            query,
            index=index,
            organization_id=organization_id,
            bot_id=bot_id,
            timeout=args.generation_timeout,
        )
        for query in regression_queries
    ]

    semantic_controls: list[dict[str, Any]] = []
    if not args.skip_semantic_controls:
        for query in (
            "บริษัทมีทุนจดทะเบียนเท่าไร",
            "กรรมการของบริษัทต้องมีสัญชาติอะไร",
        ):
            semantic_controls.append(
                await _semantic_control(
                    query,
                    organization_id=organization_id,
                    bot_id=bot_id,
                )
            )

    all_operation_results = [
        *(item["operation"] for item in container_results),
        *(item["operation"] for item in leaf_results),
        *(item["operation"] for item in comparison_results),
        *(item["operation"] for item in dynamic_fact_results),
        *regression_controls,
        *semantic_controls,
    ]
    release_ready = all(
        item.get("status") == AnswerAcceptanceStatus.PASS.value
        and item.get("passed", False)
        for item in all_operation_results
    )
    now = datetime.now(timezone.utc)
    output = Path(
        args.output
        or (
            Path(__file__).resolve().parents[1]
            / "artifacts"
            / (
                "cloud-rag-release-validation-"
                f"{now.strftime('%Y%m%dT%H%M%SZ')}.json"
            )
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "2",
        "created_at": now.isoformat(),
        "read_only": True,
        "document": {
            "id": document["id"],
            "name": document.get("name"),
            "organization_id": organization_id,
            "bot_id": bot_id,
            "active_ingestion_run_id": active_run_id,
        },
        "index_metrics": list(index_metrics),
        "structure_inventory": index.as_dict(include_text=False),
        "container_matrix": container_results,
        "leaf_sweep": leaf_results,
        "comparison_sweep": comparison_results,
        "dynamic_fact_sweep": dynamic_fact_results,
        "regression_controls": regression_controls,
        "semantic_controls": semantic_controls,
        "summary": {
            "container_count": len(containers),
            "container_passed": sum(
                item["operation"]["passed"] for item in container_results
            ),
            "container_statuses": _status_counts(
                item["operation"] for item in container_results
            ),
            "leaf_count": len(leaf_results),
            "leaf_passed": sum(item["operation"]["passed"] for item in leaf_results),
            "leaf_statuses": _status_counts(
                item["operation"] for item in leaf_results
            ),
            "comparison_count": len(comparison_results),
            "comparison_passed": sum(
                item["operation"]["passed"] for item in comparison_results
            ),
            "comparison_statuses": _status_counts(
                item["operation"] for item in comparison_results
            ),
            "dynamic_fact_count": len(dynamic_fact_results),
            "dynamic_fact_passed": sum(
                item["operation"]["passed"] for item in dynamic_fact_results
            ),
            "dynamic_fact_statuses": _status_counts(
                item["operation"] for item in dynamic_fact_results
            ),
            "regression_count": len(regression_controls),
            "regression_passed": sum(item["passed"] for item in regression_controls),
            "regression_statuses": _status_counts(regression_controls),
            "semantic_count": len(semantic_controls),
            "semantic_passed": sum(item["passed"] for item in semantic_controls),
            "semantic_statuses": _status_counts(semantic_controls),
            "total_operations": len(all_operation_results),
            "total_statuses": _status_counts(all_operation_results),
            "release_ready": release_ready,
        },
        "safety": {
            "supabase_operations": ["select"],
            "remote_mutations": 0,
            "reingestion": False,
            "migrations_applied": False,
            "deployment": False,
        },
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"VALIDATION_ARTIFACT={output.resolve()}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0 if release_ready else 1


def main() -> None:
    raise SystemExit(asyncio.run(_run(_args())))


if __name__ == "__main__":
    main()
