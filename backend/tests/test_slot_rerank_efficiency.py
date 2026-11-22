"""CPU_SLOT_RERANK_SHORTLISTING_AND_DEDUPLICATION: synthetic Harbor/Orchard retrieval speed tests."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.services import lean_retrieval as retrieval
from app.services.ai_models import RerankerService
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import fallback_transformed_query
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_retrieval import _ready_document


def _harbor_plan_with_slots(query: str, slot_specs: list[tuple[str, str, str]]):
    slots = tuple(
        EvidenceSlot(
            slot_id=f"slot-{i}",
            subject=None,
            property=key,
            request_text=desc,
            retrieval_query=rq,
            requirement=SlotRequirement.REQUIRED,
            ordinal=i,
        )
        for i, (key, desc, rq) in enumerate(slot_specs, 1)
    )
    return replace(
        build_query_plan(query),
        answer_spec=AnswerSpecification(
            AnswerShape.RECORD,
            requested_fields=tuple(RequestedField(s.property, s.request_text, True) for s in slots),
            scope={"document": "Harbor Operations Manual"},
        ),
        evidence_slot_plan=EvidenceSlotPlan(slots=slots),
        resolved_documents=(_ready_document("harbor-doc", "harbor-manual.pdf"),),
        verified_document_ids=("harbor-doc",),
    ), slots


@pytest.mark.asyncio
async def test_large_owned_pool_shortlists_to_12_and_skips_ownership_rejected_chunks(monkeypatch):
    """Pools > 12 must shortlist <= 12 accepted chunks per slot and never send rejected chunks to CrossEncoder."""
    query = "From Harbor Operations Manual, list pump pressure and crane torque limits."
    plan, slots = _harbor_plan_with_slots(
        query,
        [
            ("pump_pressure", "Harbor pump maximum pressure rating in bar", "Harbor pump maximum pressure rating"),
            ("crane_torque", "Harbor crane brake torque limit in Nm", "Harbor crane brake torque limit"),
        ],
    )
    initial = RetrievedParentChunk(
        id="p-init",
        document_id="harbor-doc",
        document_name="harbor-manual.pdf",
        ingestion_run_id="active",
        chunk_index=0,
        text="Harbor Operations Manual general overview section.",
    )
    noise = [
        RetrievedParentChunk(
            id=f"noise-{i}",
            document_id="harbor-doc",
            document_name="harbor-manual.pdf",
            ingestion_run_id="active",
            chunk_index=i + 1,
            text=f"General berth painting and dock housekeeping rule {i}.",
        )
        for i in range(35)
    ]
    rejected = [
        RetrievedParentChunk(
            id="bad-doc-1",
            document_id="other-doc",
            document_name="other.pdf",
            ingestion_run_id="active",
            chunk_index=99,
            text="Harbor pump maximum pressure rating 999 bar crane torque 999 Nm.",
        )
    ]
    target_pump = RetrievedParentChunk(
        id="target-pump",
        document_id="harbor-doc",
        document_name="harbor-manual.pdf",
        ingestion_run_id="active",
        chunk_index=40,
        text="Harbor pump maximum pressure rating is 18 bar during continuous ballast transfer.",
    )
    target_crane = RetrievedParentChunk(
        id="target-crane",
        document_id="harbor-doc",
        document_name="harbor-manual.pdf",
        ingestion_run_id="active",
        chunk_index=41,
        text="Harbor crane brake torque limit must remain locked at 450 Nm.",
    )
    owned_pool = [*noise, target_pump, target_crane, *rejected]

    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", AsyncMock(return_value=owned_pool))
    embed_mock = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
    embedding_svc = SimpleNamespace(embed_texts=embed_mock)

    async def fake_hybrid(*, query_text, **kwargs):
        if "pressure" in query_text:
            return [target_pump, noise[0]]
        return [target_crane, noise[1]]

    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", AsyncMock(side_effect=fake_hybrid))

    observed_passage_batches = []

    async def fake_rerank(*, query, passages, top_k, score_threshold=0.0):
        observed_passage_batches.append((query, list(passages), top_k))
        scored = []
        for idx, text in enumerate(passages):
            sc = 0.95 if (("pressure" in query and "18 bar" in text) or ("torque" in query and "450 Nm" in text)) else 0.1
            scored.append(SimpleNamespace(original_index=idx, score=sc))
        scored.sort(key=lambda r: -r.score)
        return scored[:top_k]

    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))

    trace = {"candidate_decisions": []}
    proofs = {}
    result, _count = await retrieval._retrieve_missing_slots(
        plan=plan,
        parents=[initial],
        owned_document_ids={"harbor-doc"},
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        authorized_document_ids=["harbor-doc"],
        trace=trace,
        proof_context=proofs,
        embedding_service=embedding_svc,
    )

    assert len(observed_passage_batches) == 2
    for _q, batch, _top_k in observed_passage_batches:
        assert len(batch) <= 12
        assert all("999" not in txt for txt in batch)
    assert trace["slot_rerank_shortlist_sizes"] == {slots[0].slot_id: 12, slots[1].slot_id: 12}
    slot_map = {s.slot_id: set(trace["per_slot_candidate_ids"][s.slot_id]) for s in slots}
    assert "target-pump" in slot_map[slots[0].slot_id]
    assert "target-crane" in slot_map[slots[1].slot_id]
    assert any(p.id == "target-pump" for p in result)
    assert any(p.id == "target-crane" for p in result)
    embed_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_duplicate_slot_queries_rerank_only_once(monkeypatch):
    """Identical normalized slot acquisition queries must deduplicate CrossEncoder calls."""
    query = "Check orchard irrigation inspection notes."
    plan, slots = _harbor_plan_with_slots(
        query,
        [
            ("valve_a", "same exact focus query", "Harbor Operations Manual shared rule"),
            ("valve_b", "same exact focus query", "  Harbor Operations Manual   shared rule  "),
        ],
    )
    pool = [
        RetrievedParentChunk(
            id=f"c-{i}",
            document_id="harbor-doc",
            document_name="harbor-manual.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"Harbor rule entry {i} for wharf valve operation.",
        )
        for i in range(4)
    ]
    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", AsyncMock(return_value=pool[1:]))
    rerank_calls = []

    async def fake_rerank(*, query, passages, top_k, score_threshold=0.0):
        rerank_calls.append(query)
        return [SimpleNamespace(original_index=i, score=0.9 - i * 0.1) for i in range(min(top_k, len(passages)))]

    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))
    trace = {"candidate_decisions": []}
    result, _ = await retrieval._retrieve_missing_slots(
        plan=plan,
        parents=[pool[0]],
        owned_document_ids={"harbor-doc"},
        organization_id="org",
        bot_id="bot",
        supabase=None,
        authorized_document_ids=["harbor-doc"],
        trace=trace,
        proof_context={},
    )
    assert len(rerank_calls) == 1
    assert trace["slot_rerank_dedup_hits"] == 1
    assert trace["per_slot_candidate_ids"][slots[0].slot_id] == trace["per_slot_candidate_ids"][slots[1].slot_id]


@pytest.mark.asyncio
async def test_plan_and_retrieve_reuses_standalone_query_scores_across_slot_and_global_rerank(monkeypatch):
    """When a single slot matches plan.standalone_query, global rerank skips re-scoring already cached chunks."""
    query = "Summarize personal activity exemption in Orchard Privacy Notice."
    plan, _slots = _harbor_plan_with_slots(
        query,
        [("exemption", "Personal household exemption rule", query)],
    )
    parents = [
        RetrievedParentChunk(
            id=f"o-{i}",
            document_id="harbor-doc",
            document_name="harbor-manual.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"Orchard clause {i}: household exemption covers purely private pruning notes." if i == 2 else f"Orchard filler paragraph {i}.",
        )
        for i in range(6)
    ]
    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", AsyncMock(return_value=parents[:3]))
    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", AsyncMock(return_value=parents[3:]))

    seen_calls = []

    async def fake_rerank(*, query, passages, top_k, score_threshold=0.0):
        seen_calls.append((query, list(passages)))
        return [
            SimpleNamespace(
                original_index=i,
                score=0.95 if "household exemption" in text else 0.2 + i * 0.01,
            )
            for i, text in enumerate(passages)
        ][:top_k]

    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(
        vector_search_top_k=10, rag_lean_top_k=5, rag_lean_min_rerank_score=0.0,
    ))

    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org",
        bot_id="bot",
        answer_path="lean",
        transform_fn=AsyncMock(return_value=fallback_transformed_query(query, "synthetic")),
        embedding_service_factory=lambda: SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1, 0.2]),
            embed_texts=AsyncMock(return_value=[[0.1, 0.2]]),
        ),
    )

    assert len(seen_calls) == 1
    assert len(res.rag_result.parent_chunks) == 3
    assert res.rag_result.retrieval_trace["global_rerank_cache_hits"] == 3
    assert res.rag_result.parent_chunks[0].id == "o-2"


def test_reranker_inference_mode_and_length_sorted_indices_remain_exact():
    """RerankerService on CPU with inference_mode keeps exact batch_size=8 and original index mapping."""
    passages = ["short note", "a significantly longer harbor maintenance inspection entry", "medium note"]
    model = MagicMock()
    model.device = "cpu"
    model.tokenizer.side_effect = lambda pairs, **_: {"input_ids": [[0] * len(p[1]) for p in pairs]}
    model.predict.side_effect = lambda pairs, **_: np.array([
        0.92 if "longer harbor" in p[1] else (0.55 if "medium" in p[1] else 0.15)
        for p in pairs
    ])
    svc = RerankerService(score_threshold=0.0)
    svc._model = model
    ranked = svc.rerank_sync("harbor inspection", passages)
    assert [r.original_index for r in ranked] == [1, 2, 0]
    assert model.predict.call_args.kwargs == {"batch_size": 8, "show_progress_bar": False}


@pytest.mark.asyncio
async def test_shortlist_retains_new_preselected_hybrid_chunks_beyond_slot_hybrid_overlap(monkeypatch):
    """When slot_hybrid_hits overlap initial_accepted[:4], shortlist still preserves up to 4 NEW initial_accepted chunks."""
    query = "From Harbor Operations Manual, what is the beacon signal cadence?"
    plan, _slots = _harbor_plan_with_slots(
        query,
        [("signal_cadence", "Harbor Operations Manual beacon signal cadence", "beacon signal cadence")],
    )
    initial_accepted = [
        RetrievedParentChunk(
            id=f"init-{i}",
            document_id="harbor-doc",
            document_name="harbor-manual.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=(
                "Beacon optical cadence flashes every 6 seconds in fog."
                if i == 5
                else f"Harbor general berth checklist entry {i}."
            ),
        )
        for i in range(8)
    ]
    noise_pool = [
        RetrievedParentChunk(
            id=f"pool-{i}",
            document_id="harbor-doc",
            document_name="harbor-manual.pdf",
            ingestion_run_id="active",
            chunk_index=20 + i,
            text=f"Beacon dock repainting and mooring ledger {i}.",
        )
        for i in range(24)
    ]
    slot_hybrid_only = noise_pool[:4]
    owned_pool = [*initial_accepted, *noise_pool]

    monkeypatch.setattr(retrieval, "fetch_document_overview_chunks", AsyncMock(return_value=owned_pool))
    monkeypatch.setattr(
        retrieval,
        "search_parent_chunks_hybrid",
        AsyncMock(return_value=[*initial_accepted[:4], *slot_hybrid_only]),
    )
    observed_batches: list[list[str]] = []

    async def fake_rerank(*, query, passages, top_k, score_threshold=0.0):
        observed_batches.append(list(passages))
        return [
            SimpleNamespace(
                original_index=idx,
                score=0.98 if "every 6 seconds" in text else 0.2,
            )
            for idx, text in enumerate(passages)
        ][:top_k]

    monkeypatch.setattr(retrieval, "get_reranker_service", lambda: SimpleNamespace(rerank=fake_rerank))
    embed_svc = SimpleNamespace(embed_texts=AsyncMock(return_value=[[0.1, 0.2]]))

    result, _count = await retrieval._retrieve_missing_slots(
        plan=plan,
        parents=initial_accepted,
        owned_document_ids={"harbor-doc"},
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        authorized_document_ids=["harbor-doc"],
        trace={"candidate_decisions": []},
        proof_context={},
        embedding_service=embed_svc,
    )

    assert len(observed_batches) == 1
    assert len(observed_batches[0]) <= 12
    assert any("every 6 seconds" in txt for txt in observed_batches[0])
    assert any(p.id == "init-5" for p in result)

