"""Synthetic bilingual (EN/TH) tests for Commit 28: retrieval ceiling and context budget calibration.

Failure classes covered (no evaluation data):
1. CROSS_LINGUAL_LOCATOR_OWNERSHIP_WIPE (verified single-doc locator fallback recovers hybrid chunks while empty verified_document_ids still fails closed).
2. MULTI_SLOT_TOP_K_CEILING (dynamic multi-slot selection headroom when >= 3 slots and default top_k >= 7; narrow top_k stays strictly capped; config default 9).
3. CONTEXT_BUDGET_JSON_AND_SYMBOL_INFLATION (estimate_tokens avoids 3x UTF-8 inflation on Unicode punctuation/symbols; compact JSON in _user_payload).
"""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.services import lean_answer as lean
from app.services import lean_retrieval as retrieval
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.query_orchestrator import build_query_plan
from app.services.query_transformer import fallback_transformed_query
from app.services.locator_navigation import StructuralNavigationResult, StructuralNavigationStatus
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from app.utils.document_structure import build_locator_plan
from tests.test_lean_answer import planned


def _ready_doc(doc_id: str, name: str) -> AuthorizedDocument:
    return AuthorizedDocument(
        id=doc_id,
        name=name,
        status="ready",
        active_ingestion_run_id="active",
    )


def _patch_retrieval(monkeypatch, parents: list[RetrievedParentChunk], scores: list[float]):
    monkeypatch.setattr(retrieval, "search_parent_chunks_hybrid", AsyncMock(return_value=list(parents)))

    async def _rerank(*, query: str, passages: list[str], top_k: int, score_threshold: float):
        return [
            SimpleNamespace(original_index=idx, score=scores[idx])
            for idx in range(min(len(passages), len(scores)))
        ][:top_k]

    monkeypatch.setattr(
        retrieval,
        "get_reranker_service",
        lambda: SimpleNamespace(rerank=AsyncMock(side_effect=_rerank)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,doc_name,parent_text,verified",
    [
        (
            "Under Cedar Solar Policy, what does Section 4 require?",
            "Cedar Solar Policy.pdf",
            "Section 4 Inspectors must calibrate sensors monthly.",
            True,
        ),
        (
            "ตามข้อ 4 ของนโยบายพลังงานแสงอาทิตย์ซีดาร์ ต้องตรวจสอบอะไรบ้าง",
            "Cedar_Solar_Policy_EN.pdf",
            "Section 4 Inspectors must verify cutoff valves monthly.",
            True,
        ),
        (
            "Under Cedar Solar Policy, what does Section 4 require?",
            "Harbor Operations Manual.pdf",
            "Section 4 Inspectors must calibrate sensors monthly.",
            False,
        ),
    ],
)
async def test_locator_verified_document_recovery_and_fail_closed_control(
    monkeypatch, query, doc_name, parent_text, verified,
):
    doc = _ready_doc("d0", doc_name)
    plan = replace(
        build_query_plan(query),
        resolved_documents=(doc,),
        verified_document_ids=("d0",) if verified else (),
    )
    parent = RetrievedParentChunk(
        id="p0",
        document_id="d0",
        document_name=doc_name,
        text=parent_text,
        ingestion_run_id="active",
        chunk_index=3,
    )
    _patch_retrieval(monkeypatch, [parent], [0.9])
    monkeypatch.setattr(retrieval, "_inventory_document_proof", lambda **_kwargs: ())
    monkeypatch.setattr(
        retrieval,
        "get_settings",
        lambda: SimpleNamespace(
            vector_search_top_k=24,
            rag_lean_top_k=9,
            rag_lean_min_rerank_score=0.0,
        ),
    )

    async def _nav_not_found(locator, **_kwargs):
        return StructuralNavigationResult(
            status=StructuralNavigationStatus.NOT_FOUND,
        )

    result = await retrieval.plan_lean_retrieval(
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=object(),
        retrieval_top_k=10,
        rerank_top_k=7,
        transform_fn=lambda q: fallback_transformed_query(q, "synthetic"),
        embedding_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1, 0.2])),
        retrieve_fn=retrieval.retrieve_and_rerank,
        locator_resolver_fn=AsyncMock(side_effect=lambda loc, **_kw: loc),
        navigation_fn=_nav_not_found,
        context_budget_chars=12000,
    )
    if verified:
        assert result.rag_result.decision == "lean_ranked_candidates"
        assert [p.id for p in result.rag_result.parent_chunks] == ["p0"]
    else:
        assert result.rag_result.decision == "lean_locator_ownership_unproven"
        assert result.rag_result.parent_chunks == []


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_top_k,slot_count,expected_count", [
    (9, 6, 10),
    (3, 6, 3),
])
async def test_multi_slot_selection_headroom_vs_narrow_top_k(
    monkeypatch, configured_top_k, slot_count, expected_count,
):
    assert Settings().rag_lean_top_k == 9
    doc = _ready_doc("d0", "greenhouse.pdf")
    parents = [
        RetrievedParentChunk(
            id=f"p{i}",
            document_id="d0",
            document_name="greenhouse.pdf",
            text=f"Slot {i % slot_count} greenhouse pump specification value {10 + i}.",
            ingestion_run_id="active",
            chunk_index=i,
        )
        for i in range(12)
    ]
    slots = tuple(
        EvidenceSlot(
            slot_id=f"slot-{i}",
            subject="greenhouse",
            property=f"spec_{i}",
            request_text=f"Specification {i}",
            retrieval_query=f"greenhouse spec {i}",
            requirement=SlotRequirement.REQUIRED,
            ordinal=i,
        )
        for i in range(slot_count)
    )
    plan = replace(
        build_query_plan("What are the greenhouse pump specifications?"),
        resolved_documents=(doc,),
        verified_document_ids=("d0",),
        evidence_slot_plan=EvidenceSlotPlan(slots=slots),
    )
    _patch_retrieval(monkeypatch, parents, [0.95 - 0.02 * i for i in range(len(parents))])
    monkeypatch.setattr(
        retrieval,
        "get_settings",
        lambda: SimpleNamespace(
            vector_search_top_k=24,
            rag_lean_top_k=configured_top_k,
            rag_lean_min_rerank_score=0.0,
        ),
    )

    result = await retrieval.plan_lean_retrieval(
        plan=plan,
        organization_id="org",
        bot_id="bot",
        supabase=None,
        retrieval_top_k=24,
        rerank_top_k=configured_top_k,
        transform_fn=lambda q: fallback_transformed_query(q, "synthetic"),
        embedding_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1, 0.2])),
        retrieve_fn=retrieval.retrieve_and_rerank,
        locator_resolver_fn=AsyncMock(return_value=build_locator_plan("")),
        navigation_fn=AsyncMock(),
        context_budget_chars=50000,
    )
    assert len(result.rag_result.parent_chunks) == expected_count


def test_estimate_tokens_avoids_unicode_symbol_byte_inflation_and_user_payload_is_compact():
    symbols = "• ▪ – — “ ” ° ± ≥ ≤ × " * 50
    est = lean.estimate_tokens(symbols)
    # 11 symbols + 11 spaces per repeat * 50 = ~550 symbols + ~550 spaces; should be far below 3x byte count (~2400).
    assert est < 1200

    p = planned("Solar pump flows 12 L/min.\n\nKeep intake screen clean.", query="What is the pump flow?")
    payload_str = lean._user_payload(p, p.rag_result.parent_chunks, unit_ids=True)
    assert '": ' not in payload_str
    assert '", "' not in payload_str
    parsed = json.loads(payload_str)
    assert len(parsed["sources"]) == 1
    assert [u["span_id"] for u in parsed["sources"][0]["units"]] == ["s1.b1", "s1.b2"]
