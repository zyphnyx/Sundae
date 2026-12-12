"""FEAT_LEAN_LITE_9B_PIPELINE: synthetic tests for RAG_LEAN_LITE_MODE."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import app.core.config as app_config
from app.core.config import Settings
from app.services import lean_answer as lean
from app.services import lean_retrieval as lr
from app.services import semantic_query_planner as sqp
from app.services import verified_prose_renderer as prose
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.lean_verification import SupportReview
from app.services.query_orchestrator import build_query_plan, plan_and_retrieve
from app.services.query_transformer import TransformedQuery
from app.services.semantic_query_planner import AuthorizedDocument
from app.services.vector_search import RetrievedParentChunk
from app.utils.query_intent import QueryIntent
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft


def _enable_lite_mode(monkeypatch: pytest.MonkeyPatch, **updates: object) -> None:
    base = app_config.get_settings()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(
        app_config,
        "_settings",
        base.model_copy(update={"rag_lean_lite_mode": True, **updates}),
    )


def _make_chunk(cid: str, doc_id: str, score: float, slot_id: str | None = None) -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=cid,
        document_id=doc_id,
        document_name=f"{doc_id}.pdf",
        chunk_index=0,
        text=f"Synthetic chunk {cid} for {doc_id}.",
        page_start=1,
        page_end=1,
        best_child_similarity=score,
        reranker_score=score,
        evidence_slot_ids=(slot_id,) if slot_id else (),
    )


def test_default_rag_lean_lite_mode_is_false() -> None:
    assert Settings.model_fields["rag_lean_lite_mode"].default is False


def test_lite_mode_tail_noise_pruning_keeps_top_chunks_and_sole_slot_carriers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    slot = EvidenceSlot(
        slot_id="slot-temp",
        subject="Cold-Room B-2",
        property="temperature",
        request_text="target temperature",
        retrieval_query="target temperature",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    chunks = [
        _make_chunk("p1", "doc-a", 0.95, "slot-temp"),
        _make_chunk("p2", "doc-a", 0.72),
        _make_chunk("p3", "doc-a", 0.55),
        _make_chunk("p4", "doc-b", 0.12),
        _make_chunk("p5", "doc-b", 0.09),
    ]
    trace: dict = {}
    pruned = lr._prune_low_score_tail_chunks(
        chunks,
        required_slots=(slot,),
        overview=False,
        is_toc_query=False,
        is_comparison=False,
        trace=trace,
    )
    assert [c.id for c in pruned] == ["p1", "p2", "p3"]
    assert trace["lean_tail_noise_pruned_count"] == 2

    # Sole slot carrier is preserved even when score is low
    slot_2 = replace(slot, slot_id="slot-sole")
    chunks_with_sole = [
        _make_chunk("p1", "doc-a", 0.95, "slot-temp"),
        _make_chunk("p2", "doc-a", 0.70),
        _make_chunk("p3", "doc-a", 0.50),
        _make_chunk("p4", "doc-b", 0.10, "slot-sole"),
        _make_chunk("p5", "doc-b", 0.08),
    ]
    pruned_sole = lr._prune_low_score_tail_chunks(
        chunks_with_sole,
        required_slots=(slot, slot_2),
        overview=False,
        is_toc_query=False,
        is_comparison=False,
        trace={},
    )
    assert [c.id for c in pruned_sole] == ["p1", "p2", "p3", "p4"]

    # Comparisons keep default non-aggressive threshold for low cross-doc chunks > 0.08
    comp = lr._prune_low_score_tail_chunks(
        chunks,
        required_slots=(slot, slot_2),
        overview=False,
        is_toc_query=False,
        is_comparison=True,
        trace={},
    )
    assert [c.id for c in comp] == ["p1", "p2", "p3", "p4", "p5"]


@pytest.mark.asyncio
async def test_lite_mode_review_omits_entity_mentions_skips_repair_and_recovers_malformed_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    source = "ห้องเย็น B-2 ตั้งอุณหภูมิเก็บรักษาที่ 4 องศาเซลเซียส"
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(
            RequestedField("temperature", "target storage temperature", required=True),
        ),
    )
    query = "ห้องเย็น B-2 เก็บรักษาที่อุณหภูมิเท่าไร"
    base_planned = planned(source, query=query)
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft(
        "ห้องเย็น B-2 เก็บรักษาที่ 4 องศาเซลเซียส",
        ["ห้องเย็น B-2"],
        address="s1.b1",
    )

    valid_review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"temperature": [1]},
        "auxiliary_claims": [],
    }
    captured: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(200, json={"message": {"content": "{not valid json"}})
        return httpx.Response(200, json={"message": {"content": json.dumps(valid_review)}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(draft_json, p, trace=trace)

    assert result.rejection_reason is None
    assert result.answer is not None and "4 องศาเซลเซียส" in result.answer
    assert len(captured) == 2
    assert "entity_mentions" not in captured[0]["format"]["properties"]
    assert "enumerated_item_support" not in captured[0]["format"]["properties"]
    assert len(captured[0]["messages"][0]["content"]) < 5000
    assert trace["lean_review_retry"]["reason"] == "parse_validation_failure"
    assert trace["lean_review_retry"]["recovered"] is True
    assert "lean_entity_mention_repair" not in trace


@pytest.mark.asyncio
async def test_lite_mode_parse_retry_fails_closed_when_retry_also_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    source = "HarborGrid depot stores 450 kWh in primary racks."
    spec = AnswerSpecification(
        AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        allow_partial=False,
        requested_fields=(RequestedField("capacity", "battery capacity", required=True),),
    )
    base_planned = planned(source, query="What is HarborGrid capacity?")
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft("HarborGrid depot stores 450 kWh.", ["HarborGrid"], address="s1.b1")

    captured: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{still bad json"}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )

    trace: dict = {}
    result = await lean.finalize_lean_response(draft_json, p, trace=trace)

    assert len(captured) == 2
    assert result.answer is None
    assert result.rejection_reason == "lean_support_review_failed"
    assert trace["lean_review_retry"]["reason"] == "parse_validation_failure"
    assert trace["lean_review_retry"]["recovered"] is False


@pytest.mark.asyncio
async def test_lite_mode_verified_partial_delivery_and_unanswerable_refusal_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    source = "HarborGrid racks require monthly seal checks, log checks, and thermal checks."
    spec = AnswerSpecification(
        AnswerShape.RECORDS,
        operation="list",
        cardinality="all",
        allow_partial=False,
        requested_fields=(RequestedField("checks", "required inspections", required=True),),
    )
    base_planned = planned(source, query="List all HarborGrid inspections.")
    p = replace(base_planned, plan=replace(base_planned.plan, answer_spec=spec))
    draft_json = unit_draft(
        "HarborGrid racks require monthly seal checks.",
        ["HarborGrid"],
        address="s1.b1",
    )

    # Strict collection with collection_complete=False still delivers verified partial in lite mode
    partial_review = {
        "absence_claims": [],
        "supported": [True],
        "field_support": {"checks": [1]},
        "collection_complete": False,
        "auxiliary_claims": [],
    }
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"message": {"content": json.dumps(partial_review)}})
            ),
            **kwargs,
        ),
    )
    res_partial = await lean.finalize_lean_response(draft_json, p, trace={})
    assert res_partial.rejection_reason is None
    assert res_partial.answer is not None and "monthly seal checks" in res_partial.answer
    assert res_partial.partial is True

    # Unsupported claim STILL fails closed even in lite mode
    unsupported_review = {
        "absence_claims": [],
        "supported": [False],
        "field_support": {"checks": []},
        "collection_complete": False,
        "auxiliary_claims": [],
    }
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"message": {"content": json.dumps(unsupported_review)}})
            ),
            **kwargs,
        ),
    )
    res_unsupported = await lean.finalize_lean_response(draft_json, p, trace={})
    assert res_unsupported.answer is None
    assert res_unsupported.rejection_reason == "lean_claim_unsupported"

    # Unanswerable status='not_found' draft STILL refuses cleanly without hitting reviewer
    not_found_draft = json.dumps({"evidence": [], "claims": [], "status": "not_found", "missing_fields": []})
    res_refused = await lean.finalize_lean_response(not_found_draft, p, trace={})
    assert res_refused.answer is None
    assert res_refused.refused is True


@pytest.mark.asyncio
async def test_lite_mode_truncation_retry_caps_claims_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    source = "HarborGrid depot stores 450 kWh across racks."
    p = planned(source, query="What capacity does HarborGrid store?")
    captured: list[dict] = []
    valid_draft = json.loads(unit_draft("HarborGrid depot stores 450 kWh.", ["HarborGrid"], address="s1.b1"))

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(200, json={"message": {"content": '{"claims":['}, "done_reason": "length"})
        return httpx.Response(200, json={"message": {"content": json.dumps(valid_draft)}, "done_reason": "stop"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    raw = await lean.generate_lean_response(p, trace={})
    assert raw
    assert len(captured) == 2
    assert captured[1]["format"]["properties"]["claims"]["maxItems"] <= 8
    assert "at most 6 brief claims" in captured[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_lite_mode_prose_renderer_skips_zero_yield_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    bullets = "- HarborGrid depot stores 450 kWh [1]"
    captured: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        # Drops required number 450 -> triggers dropped_number validation failure
        return httpx.Response(200, json={"message": {"content": "HarborGrid depot stores electrical energy [1]."}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        prose.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    trace: dict = {}
    out = await prose.render_verified_prose("What does HarborGrid store?", bullets, trace=trace)
    assert len(captured) == 1
    assert out == bullets
    assert trace["lean_prose_synthesis"]["status"] == "fallback"
    assert trace["lean_prose_synthesis"]["reason"] == "dropped_number"
    assert "retried" not in trace["lean_prose_synthesis"]


@pytest.mark.asyncio
async def test_lite_mode_plan_lean_retrieval_non_comparison_caps_selection_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(
        monkeypatch,
        rag_lean_top_k=9,
        rag_lean_min_rerank_score=0.4,
        vector_search_top_k=24,
    )
    query = "What is the HarborGrid station inspection voltage?"
    pool = [
        RetrievedParentChunk(
            id=f"hg-{i}",
            document_id="doc-harbor",
            document_name="HarborGrid.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"HarborGrid station inspection note {i}: nominal voltage is 480V.",
        )
        for i in range(9)
    ]

    async def rerank_chunks(*, passages, top_k, **kwargs):
        return [
            SimpleNamespace(original_index=i, score=0.95 - (i * 0.02))
            for i in range(min(top_k, len(passages)))
        ]

    monkeypatch.setattr(lr, "search_parent_chunks_hybrid", AsyncMock(return_value=pool))
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(side_effect=rerank_chunks)))
    plan = replace(
        build_query_plan(query),
        evidence_slot_plan=EvidenceSlotPlan(),
        answer_spec=SimpleNamespace(cardinality=None),
        resolved_documents=(AuthorizedDocument(id="doc-harbor", name="HarborGrid.pdf", status="ready", active_ingestion_run_id="active"),),
    )
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="synthetic_lite_selection_cap",
    )
    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org-test",
        bot_id="bot-test",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieval_top_k=12,
        rerank_top_k=9,
        transform_fn=AsyncMock(return_value=transformed),
    )
    assert res.rag_result.parent_chunks
    assert len(res.rag_result.parent_chunks) <= 6


@pytest.mark.asyncio
async def test_lite_mode_plan_lean_retrieval_comparison_preserves_higher_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(
        monkeypatch,
        rag_lean_top_k=9,
        rag_lean_min_rerank_score=0.4,
        vector_search_top_k=24,
    )
    query = "Compare Cold-Room B-2 and Cold-Room B-3 cooling targets."
    pool = [
        RetrievedParentChunk(
            id=f"cr-{i}",
            document_id="doc-coldroom",
            document_name="ColdRoomSpecs.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"Cold-Room B-{(i % 2) + 2} section {i}: holds 4 C chilled air.",
        )
        for i in range(8)
    ]

    async def rerank_chunks(*, passages, top_k, **kwargs):
        return [
            SimpleNamespace(original_index=i, score=0.95 - (i * 0.02))
            for i in range(min(top_k, len(passages)))
        ]

    monkeypatch.setattr(lr, "search_parent_chunks_hybrid", AsyncMock(return_value=pool))
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(side_effect=rerank_chunks)))
    base_plan = build_query_plan(query)
    plan = replace(
        base_plan,
        effective_classification=replace(
            base_plan.effective_classification,
            intent=QueryIntent.COMPARISON,
            comparison_terms=("Cold-Room B-2", "Cold-Room B-3"),
        ),
        evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(AuthorizedDocument(id="doc-coldroom", name="ColdRoomSpecs.pdf", status="ready", active_ingestion_run_id="active"),),
    )
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="synthetic_lite_comparison",
    )
    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org-test",
        bot_id="bot-test",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieval_top_k=12,
        rerank_top_k=9,
        transform_fn=AsyncMock(return_value=transformed),
    )
    assert len(res.rag_result.parent_chunks) > 6


def test_lite_mode_merge_split_support_reviews_handles_lite_mode_flag() -> None:
    left = SupportReview(
        supported=[True],
        absence_claims=[],
        field_support={"items": [1]},
        enumerated_item_support={"item_1": [1]},
        auxiliary_claims=[],
    )
    right = SupportReview(
        supported=[True],
        absence_claims=[],
        field_support={"items": [1]},
        enumerated_item_support={"item_1": [1]},
        auxiliary_claims=[],
    )
    merged_lite = lean._merge_split_support_reviews(
        left,
        right,
        left_claim_count=1,
        required_fields=("items",),
        collection=True,
        enumerated_item_ids=("item_1",),
        lite_mode=True,
    )
    assert merged_lite.enumerated_item_support is None
    assert merged_lite.field_support == {"items": [1, 2]}

    merged_full = lean._merge_split_support_reviews(
        left,
        right,
        left_claim_count=1,
        required_fields=("items",),
        collection=True,
        enumerated_item_ids=("item_1",),
        lite_mode=False,
    )
    assert merged_full.enumerated_item_support == {"item_1": [1, 2]}


def _synthetic_planner_response(query: str, language: str, handle: str) -> dict:
    return {
        "intent": "fact_qa",
        "operation": "extract",
        "answer_shape": "scalar",
        "cardinality": "one",
        "evidence_domains": ["document_content"],
        "retrieval_query": query,
        "standalone_query": query,
        "subject": "HarborGrid" if language == "en" else "ห้องเย็น B-2",
        "requested_fields": [
            {
                "key": "voltage" if language == "en" else "อุณหภูมิ",
                "description": "inspection voltage" if language == "en" else "อุณหภูมิเป้าหมาย",
                "required": True,
            }
        ],
        "scope": {},
        "qualifiers": [],
        "relations": [],
        "filters": [],
        "document_handles": [handle],
        "clarification_reason": None,
        "comparison_terms": [],
        "allow_partial": True,
        "confidence": 0.95,
        "document_reference": {"kind": "none", "text": None},
        "response_language": language,
    }


@pytest.mark.asyncio
async def test_lite_mode_planner_uses_compact_prompt_and_preserves_schema_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(monkeypatch)
    assert len(sqp._LITE_PLANNER_PROMPT) < 5000
    assert len(sqp._LITE_PLANNER_PROMPT) < len(sqp._PROMPT) * 0.45

    docs = (
        AuthorizedDocument(
            id="uuid-harbor-1",
            name="HarborGrid.pdf",
            status="ready",
            active_ingestion_run_id="run-1",
        ),
    )
    handle = next(iter(sqp.authorized_document_handles(docs)))
    captured: list[dict] = []
    real_client = httpx.AsyncClient

    for query, lang in (
        ("What is the HarborGrid station inspection voltage?", "en"),
        ("ห้องเย็น B-2 ตั้งอุณหภูมิเก็บรักษาไว้ที่กี่องศา", "th"),
    ):
        captured.clear()

        def respond(request: httpx.Request, q: str = query, lng: str = lang, h: str = handle) -> httpx.Response:
            body = json.loads(request.content)
            captured.append(body)
            return httpx.Response(200, json={"message": {"content": json.dumps(_synthetic_planner_response(q, lng, h))}})

        monkeypatch.setattr(
            sqp.httpx,
            "AsyncClient",
            lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
        )
        decision = await sqp.plan_semantic_query(
            user_query=query,
            previous_query=None,
            authorized_documents=docs,
        )
        assert len(captured) == 1
        req = captured[0]
        assert req["messages"][0]["content"] == sqp._LITE_PLANNER_PROMPT
        assert req["options"]["num_predict"] == sqp.PLANNER_LITE_NUM_PREDICT
        assert req["think"] is False
        assert req["options"]["temperature"] == 0
        assert decision.response_language == lang
        assert decision.document_ids == ("uuid-harbor-1",)


@pytest.mark.asyncio
async def test_default_planner_uses_full_prompt_when_lite_mode_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = app_config.get_settings()
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "false")
    monkeypatch.setattr(
        app_config,
        "_settings",
        base.model_copy(update={"rag_lean_lite_mode": False}),
    )
    docs = (
        AuthorizedDocument(
            id="uuid-harbor-1",
            name="HarborGrid.pdf",
            status="ready",
            active_ingestion_run_id="run-1",
        ),
    )
    handle = next(iter(sqp.authorized_document_handles(docs)))
    captured: list[dict] = []
    real_client = httpx.AsyncClient
    query = "What is the HarborGrid station inspection voltage?"

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(200, json={"message": {"content": json.dumps(_synthetic_planner_response(query, "en", handle))}})

    monkeypatch.setattr(
        sqp.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    decision = await sqp.plan_semantic_query(
        user_query=query,
        previous_query=None,
        authorized_documents=docs,
    )
    assert len(captured) == 1
    assert captured[0]["messages"][0]["content"] == sqp._PROMPT
    assert captured[0]["options"]["num_predict"] == sqp.PLANNER_NUM_PREDICT
    assert decision.document_ids == ("uuid-harbor-1",)


@pytest.mark.asyncio
async def test_lite_mode_global_rerank_caps_non_comparison_pool_preserving_slot_carriers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_lite_mode(
        monkeypatch,
        rag_lean_top_k=9,
        rag_lean_min_rerank_score=0.4,
        vector_search_top_k=24,
    )
    slot = EvidenceSlot(
        slot_id="slot-volt",
        subject="HarborGrid",
        property="inspection voltage",
        request_text="inspection voltage",
        retrieval_query="HarborGrid inspection voltage",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    pool = [
        RetrievedParentChunk(
            id=f"hg-{i}",
            document_id="doc-harbor",
            document_name="HarborGrid.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=(
                "HarborGrid voltage inspection carrier spec: 480V busbar."
                if i == 21
                else f"HarborGrid general maintenance paragraph {i}."
            ),
            evidence_slot_ids=("slot-volt",) if i == 21 else (),
        )
        for i in range(24)
    ]
    rerank_calls: list[list[str]] = []

    async def rerank_chunks(*, passages, top_k, **kwargs):
        rerank_calls.append(list(passages))
        return [
            SimpleNamespace(original_index=idx, score=0.95 if "480V" in p else 0.70 - idx * 0.01)
            for idx, p in enumerate(passages[:top_k])
        ]

    monkeypatch.setattr(lr, "search_parent_chunks_hybrid", AsyncMock(return_value=pool))
    monkeypatch.setattr(lr, "fetch_document_overview_chunks", AsyncMock(return_value=[]))
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(side_effect=rerank_chunks)))

    query = "What is the HarborGrid station inspection voltage?"
    base_plan = build_query_plan(query)
    plan = replace(
        base_plan,
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,), max_subqueries=1),
        answer_spec=SimpleNamespace(cardinality="one"),
        resolved_documents=(
            AuthorizedDocument(
                id="doc-harbor",
                name="HarborGrid.pdf",
                status="ready",
                active_ingestion_run_id="active",
            ),
        ),
    )
    transformed = TransformedQuery(
        original_query=query,
        canonical_query=query,
        lexical_query=query,
        keywords=[],
        used_llm=False,
        transform_reason="synthetic_global_rerank_cap",
    )
    res = await plan_and_retrieve(
        user_query=query,
        query_plan=plan,
        organization_id="org-test",
        bot_id="bot-test",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieval_top_k=24,
        rerank_top_k=9,
        transform_fn=AsyncMock(return_value=transformed),
    )
    assert res.rag_result.parent_chunks
    global_passages = rerank_calls[-1]
    assert len(global_passages) <= lr._LITE_MAX_GLOBAL_RERANK_POOL
    assert any("480V" in p for p in global_passages)
    assert res.rag_result.retrieval_trace["lean_lite_rerank_pool_capped_from"] == 24

    # Comparison query with 24 chunks must NOT be capped
    rerank_calls.clear()
    comp_query = "Compare Cold-Room B-2 and Cold-Room B-3 thermal limits."
    comp_base = build_query_plan(comp_query)
    comp_plan = replace(
        comp_base,
        effective_classification=replace(
            comp_base.effective_classification,
            intent=QueryIntent.COMPARISON,
            comparison_terms=("Cold-Room B-2", "Cold-Room B-3"),
        ),
        evidence_slot_plan=EvidenceSlotPlan(),
        resolved_documents=(
            AuthorizedDocument(
                id="doc-harbor",
                name="HarborGrid.pdf",
                status="ready",
                active_ingestion_run_id="active",
            ),
        ),
    )
    comp_res = await plan_and_retrieve(
        user_query=comp_query,
        query_plan=comp_plan,
        organization_id="org-test",
        bot_id="bot-test",
        answer_path="lean",
        embedding_service_factory=lambda: SimpleNamespace(embed_query=AsyncMock(return_value=[0.1])),
        retrieval_top_k=24,
        rerank_top_k=9,
        transform_fn=AsyncMock(return_value=replace(transformed, original_query=comp_query, canonical_query=comp_query, lexical_query=comp_query)),
    )
    assert len(rerank_calls[-1]) == 24
    assert "lean_lite_rerank_pool_capped_from" not in comp_res.rag_result.retrieval_trace


@pytest.mark.asyncio
async def test_lite_mode_slot_rerank_pool_capped_at_8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = [
        RetrievedParentChunk(
            id=f"cr-{i}",
            document_id="doc-coldroom",
            document_name="ColdRoomSpecs.pdf",
            ingestion_run_id="active",
            chunk_index=i,
            text=f"ห้องเย็น B-2 ส่วนที่ {i}: ควบคุมอุณหภูมิ 4 องศาเซลเซียส",
        )
        for i in range(14)
    ]
    slot = EvidenceSlot(
        slot_id="slot-cr",
        subject="Cold-Room B-2",
        property="target temperature",
        request_text="target temperature",
        retrieval_query="Cold-Room B-2 target temperature",
        requirement=SlotRequirement.REQUIRED,
        ordinal=0,
    )
    query = "ห้องเย็น B-2 ตั้งอุณหภูมิไว้เท่าใด"
    plan = replace(
        build_query_plan(query),
        evidence_slot_plan=EvidenceSlotPlan(slots=(slot,), max_subqueries=1),
        resolved_documents=(
            AuthorizedDocument(
                id="doc-coldroom",
                name="ColdRoomSpecs.pdf",
                status="ready",
                active_ingestion_run_id="active",
            ),
        ),
    )
    seen_lengths: list[int] = []

    async def rerank_chunks(*, passages, top_k, **kwargs):
        seen_lengths.append(len(passages))
        return [SimpleNamespace(original_index=i, score=0.9 - i * 0.01) for i in range(min(top_k, len(passages)))]

    monkeypatch.setattr(lr, "fetch_document_overview_chunks", AsyncMock(return_value=pool))
    monkeypatch.setattr(lr, "get_reranker_service", lambda: SimpleNamespace(rerank=AsyncMock(side_effect=rerank_chunks)))

    # Lite mode -> capped at 8
    _enable_lite_mode(monkeypatch)
    trace_lite: dict = {"candidate_decisions": []}
    await lr._retrieve_missing_slots(
        plan=plan,
        parents=[],
        owned_document_ids={"doc-coldroom"},
        organization_id="org-test",
        bot_id="bot-test",
        supabase=None,
        authorized_document_ids=("doc-coldroom",),
        trace=trace_lite,
        proof_context={},
    )
    assert seen_lengths[-1] == 8

    # Full mode -> default 12
    base = app_config.get_settings()
    monkeypatch.setattr(app_config, "_settings", base.model_copy(update={"rag_lean_lite_mode": False}))
    trace_full: dict = {"candidate_decisions": []}
    await lr._retrieve_missing_slots(
        plan=plan,
        parents=[],
        owned_document_ids={"doc-coldroom"},
        organization_id="org-test",
        bot_id="bot-test",
        supabase=None,
        authorized_document_ids=("doc-coldroom",),
        trace=trace_full,
        proof_context={},
    )
    assert seen_lengths[-1] == 12
