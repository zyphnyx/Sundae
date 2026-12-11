"""FEAT_LEAN_LITE_9B_PIPELINE: synthetic tests for RAG_LEAN_LITE_MODE."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

import app.core.config as app_config
from app.core.config import Settings
from app.services import lean_answer as lean
from app.services import lean_retrieval as lr
from app.services import verified_prose_renderer as prose
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.evidence_slots import EvidenceSlot, EvidenceSlotPlan, SlotRequirement
from app.services.vector_search import RetrievedParentChunk
from tests.test_lean_answer import planned
from tests.test_lean_unit_citations import unit_draft


def _enable_lite_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_LEAN_LITE_MODE", "true")
    monkeypatch.setattr(
        app_config,
        "_settings",
        app_config.get_settings().model_copy(update={"rag_lean_lite_mode": True}),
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
