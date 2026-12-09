"""Synthetic tests for Retrieval Precision Hygiene (Commit 2 / Option 2).

Failure classes:
- UNSCORED_GLOBAL_RERANK_TAIL_DISABLES_PRUNING
- LOW_SCORE_HYBRID_ANCHOR_DISPLACEMENT
- CROSS_DOCUMENT_TAIL_NOISE_CONTAMINATION
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.lean_retrieval import _prune_low_score_tail_chunks, _select_with_required_slot_coverage
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import TransformedQuery
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent

SYNTHETIC_DOMAINS = [
    (
        "aurora-boiler",
        "Aurora_Boiler_SOP.pdf",
        "Aurora_Uniform_Code.pdf",
        "What citric acid concentration is used to descale the Aurora espresso manifold?",
        "Dual-boiler weekly descaling uses a 2.5% food-grade citric acid flush at 65 C.",
    ),
    (
        "kestrel-valve",
        "Kestrel_Cooling_Manual.pdf",
        "Kestrel_Warehouse_Checklist.pdf",
        "วาล์วระบายความร้อน Kestrel V-4 เปิดที่แรงดันกี่บาร์",
        "วาล์วระบายความร้อน Kestrel V-4 มีแรงดันเปิดนิรภัยที่ 25 บาร์ในโหมดมาตรฐาน",
    ),
]


def _chunk(
    idx: int,
    score: float | None,
    *,
    doc_id: str,
    doc_name: str,
    slot_id: str | None = None,
    text: str | None = None,
) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=f"{doc_id}-c{idx}",
        document_id=doc_id,
        document_name=doc_name,
        ingestion_run_id="active",
        chunk_index=idx,
        text=text or f"Operational procedure clause {idx} from {doc_name}.",
        reranker_score=score,
        evidence_slot_ids=(slot_id,) if slot_id else (),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("doc_id", "doc_name", "noise_doc_name", "query", "target_text"),
    SYNTHETIC_DOMAINS,
)
async def test_plan_and_retrieve_scores_rescued_anchors_and_prunes_extreme_noise(
    monkeypatch, doc_id: str, doc_name: str, noise_doc_name: str, query: str, target_text: str
) -> None:
    """When floor==0 and top_k>=5 with preselection_anchors, rerank scores all parents so tail pruning executes cleanly."""
    # parents[0] is a low-relevance initial hybrid anchor (0.02); parents[3..8] hold high-relevance body chunks.
    parents = [
        RetrievedParentChunk(
            id=f"{doc_id}-anchor-low",
            document_id=doc_id,
            document_name=doc_name,
            ingestion_run_id="active",
            chunk_index=0,
            text=f"General store greeting and housekeeping preface for {doc_name}.",
        ),
        *[
            RetrievedParentChunk(
                id=f"{doc_id}-p{i}",
                document_id=doc_id,
                document_name=doc_name,
                ingestion_run_id="active",
                chunk_index=i,
                text=(
                    target_text
                    if i == 3
                    else f"Supporting engineering maintenance clause {i} referencing {doc_name}."
                ),
            )
            for i in range(1, 10)
        ],
    ]
    score_map = {
        f"{doc_id}-anchor-low": 0.02,
        f"{doc_id}-p1": 0.88,
        f"{doc_id}-p2": 0.80,
        f"{doc_id}-p3": 0.95,
        f"{doc_id}-p4": 0.70,
        f"{doc_id}-p5": 0.62,
        f"{doc_id}-p6": 0.55,
        f"{doc_id}-p7": 0.04,
        f"{doc_id}-p8": 0.03,
        f"{doc_id}-p9": 0.01,
    }

    async def fake_hybrid(**kwargs):
        return parents[: kwargs["top_k"]]

    async def fake_rerank(*, passages, top_k, **kwargs):
        scored = []
        for idx, text in enumerate(passages):
            pid = parents[idx].id
            scored.append((score_map[pid], idx))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [SimpleNamespace(original_index=idx, score=sc) for sc, idx in scored[:top_k]]

    rerank = AsyncMock(side_effect=fake_rerank)
    monkeypatch.setattr("app.services.lean_retrieval.search_parent_chunks_hybrid", AsyncMock(side_effect=fake_hybrid))
    monkeypatch.setattr("app.services.lean_retrieval.get_reranker_service", lambda: SimpleNamespace(rerank=rerank))
    monkeypatch.setattr(
        "app.services.lean_retrieval.get_settings",
        lambda: SimpleNamespace(vector_search_top_k=24, rag_lean_top_k=7, rag_lean_min_rerank_score=0.0),
    )

    plan = replace(
        build_query_plan(query),
        evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(
            AuthorizedDocument(id=doc_id, name=doc_name, status="ready", active_ingestion_run_id="active"),
            AuthorizedDocument(id=f"{doc_id}-other", name=noise_doc_name, status="ready", active_ingestion_run_id="active"),
        ),
    )
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="synthetic_precision_hygiene",
    )
    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieval_top_k=24,
        rerank_top_k=7,
        transform_fn=AsyncMock(return_value=transformed),
    )

    assert rerank.await_args.kwargs["top_k"] == len(parents)
    selected_ids = [c.id for c in res.rag_result.parent_chunks]
    assert f"{doc_id}-anchor-low" not in selected_ids
    assert f"{doc_id}-p3" in selected_ids
    assert "lean_tail_noise_pruned_count" in res.rag_result.retrieval_trace
    assert res.rag_result.retrieval_trace["lean_tail_noise_pruned_count"] >= 1


@pytest.mark.parametrize(
    ("doc_id", "doc_name", "noise_doc_name", "query", "target_text"),
    SYNTHETIC_DOMAINS,
)
def test_hybrid_anchor_gating_drops_noise_anchors_and_keeps_moderate_anchors(
    doc_id: str, doc_name: str, noise_doc_name: str, query: str, target_text: str
) -> None:
    ranked = [
        _chunk(0, 0.90, doc_id=doc_id, doc_name=doc_name, text=target_text),
        _chunk(1, 0.82, doc_id=doc_id, doc_name=doc_name),
        _chunk(2, 0.74, doc_id=doc_id, doc_name=doc_name),
        _chunk(3, 0.65, doc_id=doc_id, doc_name=doc_name),
        _chunk(4, 0.55, doc_id=doc_id, doc_name=doc_name),
        _chunk(5, 0.45, doc_id=doc_id, doc_name=doc_name),
        _chunk(6, 0.40, doc_id=doc_id, doc_name=doc_name),
        _chunk(7, 0.35, doc_id=doc_id, doc_name=doc_name),
        _chunk(8, 0.02, doc_id=doc_id, doc_name=noise_doc_name),
    ]

    # Low-score anchor (0.02 vs max=0.90, floor=0.08) must NOT displace rank #5/#6.
    trace_low: dict = {}
    selected_low = _select_with_required_slot_coverage(
        parents=ranked,
        ranked=ranked,
        required_slots=(),
        limit=7,
        preselection_anchors=[ranked[8]],
        trace=trace_low,
    )
    assert [c.id for c in selected_low] == [ranked[i].id for i in range(7)]
    assert "hybrid_anchor_preserved_ids" not in trace_low

    # Moderate-score anchor (0.35 >= floor 0.08) IS still preserved in tail headroom.
    trace_mod: dict = {}
    selected_mod = _select_with_required_slot_coverage(
        parents=ranked,
        ranked=ranked,
        required_slots=(),
        limit=7,
        preselection_anchors=[ranked[7]],
        trace=trace_mod,
    )
    assert ranked[7].id in [c.id for c in selected_mod]
    assert trace_mod["hybrid_anchor_preserved_ids"] == [ranked[7].id]


@pytest.mark.parametrize(
    ("doc_id", "doc_name", "noise_doc_name", "query", "target_text"),
    SYNTHETIC_DOMAINS,
)
def test_cross_document_tail_noise_pruning_respects_slot_carriers_and_comparisons(
    doc_id: str, doc_name: str, noise_doc_name: str, query: str, target_text: str
) -> None:
    other_doc = f"{doc_id}-unrelated"
    slot = EvidenceSlot(
        slot_id="slot-req",
        subject=None,
        property="limit",
        request_text=query,
        retrieval_query=query,
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    selected = [
        _chunk(0, 0.90, doc_id=doc_id, doc_name=doc_name, text=target_text),
        _chunk(1, 0.85, doc_id=doc_id, doc_name=doc_name),
        _chunk(2, 0.78, doc_id=doc_id, doc_name=doc_name),
        _chunk(3, 0.70, doc_id=doc_id, doc_name=doc_name),
        _chunk(4, 0.50, doc_id=doc_id, doc_name=doc_name),
        _chunk(5, 0.15, doc_id=doc_id, doc_name=doc_name),  # same doc >= 0.08 -> keep
        _chunk(6, 0.15, doc_id=other_doc, doc_name=noise_doc_name),  # cross-doc < 0.225 -> prune
        _chunk(7, 0.10, doc_id=other_doc, doc_name=noise_doc_name, slot_id="slot-req"),  # sole carrier -> keep
    ]

    trace_non_cmp: dict = {}
    pruned_non_cmp = _prune_low_score_tail_chunks(
        selected,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        is_comparison=False,
        trace=trace_non_cmp,
    )
    pruned_ids = [c.id for c in pruned_non_cmp]
    assert f"{doc_id}-c5" in pruned_ids
    assert f"{other_doc}-c6" not in pruned_ids
    assert f"{other_doc}-c7" in pruned_ids
    assert trace_non_cmp["lean_tail_noise_pruned_count"] == 1

    # Comparison queries keep cross-document chunks above standard tail_floor (0.08).
    trace_cmp: dict = {}
    pruned_cmp = _prune_low_score_tail_chunks(
        selected,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        is_comparison=True,
        trace=trace_cmp,
    )
    assert f"{other_doc}-c6" in [c.id for c in pruned_cmp]
    assert trace_cmp["lean_tail_noise_pruned_count"] == 0
