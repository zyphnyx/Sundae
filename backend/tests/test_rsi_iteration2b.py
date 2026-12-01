"""Synthetic unit and Argon-compliant E2E tests for RSI Iteration 2b:
- LEAN_REVIEW_SPLIT_BATCH_BUDGET_RECOVERY
"""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_review_http(monkeypatch, responses: list[dict]):
    captured: list[tuple[httpx.Request, dict]] = []
    remaining = list(responses)

    async def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request, body))
        payload = remaining.pop(0)
        return httpx.Response(200, json={"message": {"content": json.dumps(payload)}, "done": True})

    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(respond), **kwargs),
    )
    return captured


def _make_split_fixture(*, cardinality: str = "one", shape: AnswerShape = AnswerShape.RECORD):
    pad = "Verify bearing oil temperature remains within normal limits during standby operation. " * 8
    sources = [
        f"Turbine Manual Section {i}\n\nDevice TBX-{i} operates at {10 + i}0 psi. {pad}"
        for i in range(1, 5)
    ]
    base = planned(*sources, query="List pressure limits for all turbine devices.")
    spec = AnswerSpecification(
        answer_shape=shape,
        operation="extract",
        cardinality=cardinality,
        requested_fields=(RequestedField("pressure", "Operating pressure", True),),
        scope={"subject": "turbine devices"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(base, plan=replace(base.plan, answer_spec=spec))
    quotes = [
        lean.LeanQuote(source=i, span_id=f"s{i}.b2", quote=f"Device TBX-{i} operates at {10 + i}0 psi. {pad}")
        for i in range(1, 5)
    ]
    for q in quotes:
        q._unit_citation = True
    claims = [
        lean.LeanClaim(text=f"Device TBX-{i} operates at {10 + i}0 psi.", evidence=[i], entities=[f"TBX-{i}"])
        for i in range(1, 5)
    ]
    draft = lean.LeanDraft(evidence=quotes, claims=claims, status="answered", missing_fields=[])
    return p, draft


@pytest.mark.asyncio
async def test_review_splits_on_strict_prompt_overflow_and_merges_indices(monkeypatch) -> None:
    p, full_draft = _make_split_fixture()
    full_ok = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [["TBX-1"], ["TBX-2"], ["TBX-3"], ["TBX-4"]],
        "field_support": {"pressure": [1, 2, 3, 4]},
        "auxiliary_claims": [],
        "absence_drops": [],
        "auxiliary_drops": [],
    }
    probe = _mock_review_http(monkeypatch, [full_ok])
    base_settings = lean.get_settings()
    roomy = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": 50000})
    monkeypatch.setattr(lean, "get_settings", lambda: roomy)
    excluded = (("Oil color is unmentioned.", "absence"), ("Peripheral maintenance note.", "aux"))
    await lean.review_lean_claims(p, full_draft, trace={}, excluded_claims=excluded)
    full_prompt_tokens = lean._estimated_prompt_tokens(probe[0][1]["messages"])

    # Tight context below full_prompt_tokens triggers prompt-overflow split (2 + 2 claims).
    tight = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": full_prompt_tokens - 5})
    monkeypatch.setattr(lean, "get_settings", lambda: tight)
    left_resp = {
        "absence_claims": [2],
        "supported": [True, False],
        "entity_mentions": [["TBX-1"], []],
        "field_support": {"pressure": [1]},
        "auxiliary_claims": [],
        "absence_drops": [1],
        "auxiliary_drops": [2],
    }
    right_resp = {
        "absence_claims": [2],
        "supported": [True, True],
        "entity_mentions": [["TBX-3"], ["TBX-4"]],
        "field_support": {"pressure": [1]},
        "auxiliary_claims": [2],
    }
    captured = _mock_review_http(monkeypatch, [left_resp, right_resp])

    trace: dict = {}
    merged = await lean.review_lean_claims(p, full_draft, trace=trace, excluded_claims=excluded)

    assert len(captured) == 2
    for req, req_body in captured:
        assert req.method == "POST"
        assert req.url.path.endswith("/api/chat")
        assert req_body["options"]["temperature"] == 0.0
        assert req_body["options"]["num_ctx"] == full_prompt_tokens - 5
        assert "field_support" in req_body["format"]["properties"]

    left_sent = json.loads(captured[0][1]["messages"][-1]["content"])
    right_sent = json.loads(captured[1][1]["messages"][-1]["content"])
    assert len(left_sent["draft"]["claims"]) == 2
    assert len(left_sent["draft"]["evidence"]) == 2
    assert len(left_sent["excluded_claims"]) == 2
    assert len(right_sent["draft"]["claims"]) == 2
    assert len(right_sent["draft"]["evidence"]) == 2
    assert right_sent["excluded_claims"] == []
    assert [c["evidence"] for c in right_sent["claim_evidence"]] == [[1], [2]]

    assert any(b.get("status") == "split_batched" and b.get("claim_count") == 4 for b in trace["lean_budget"])
    assert merged.supported == [True, False, True, True]
    assert merged.entity_mentions == [["TBX-1"], [], ["TBX-3"], ["TBX-4"]]
    assert merged.field_support == {"pressure": [1, 3]}
    assert merged.absence_claims == [2, 4]
    assert merged.auxiliary_claims == [4]
    assert merged.absence_drops == [1]
    assert merged.auxiliary_drops == [2]


@pytest.mark.asyncio
async def test_single_claim_prompt_overflow_still_fails_closed(monkeypatch) -> None:
    p, full_draft = _make_split_fixture()
    one_draft = lean.LeanDraft(
        evidence=[full_draft.evidence[0]],
        claims=[lean.LeanClaim(text=full_draft.claims[0].text, evidence=[1], entities=["TBX-1"])],
        status="answered",
        missing_fields=[],
    )
    base_settings = lean.get_settings()
    tiny = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": 200})
    monkeypatch.setattr(lean, "get_settings", lambda: tiny)
    captured = _mock_review_http(monkeypatch, [])

    trace: dict = {}
    with pytest.raises(ValueError, match="^lean_review_budget_exceeded$"):
        await lean.review_lean_claims(p, one_draft, trace=trace)
    assert len(captured) == 0
    assert trace["lean_budget"][-1]["status"] == "exceeded"


@pytest.mark.asyncio
async def test_split_review_collection_complete_merges_strictly(monkeypatch) -> None:
    p, full_draft = _make_split_fixture(cardinality="all", shape=AnswerShape.RECORDS)
    full_ok = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [["TBX-1"], ["TBX-2"], ["TBX-3"], ["TBX-4"]],
        "collection_complete": True,
        "field_support": {"pressure": [1, 2, 3, 4]},
        "auxiliary_claims": [],
    }
    probe = _mock_review_http(monkeypatch, [full_ok])
    base_settings = lean.get_settings()
    roomy = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": 50000})
    monkeypatch.setattr(lean, "get_settings", lambda: roomy)
    await lean.review_lean_claims(p, full_draft, trace={})
    full_prompt_tokens = lean._estimated_prompt_tokens(probe[0][1]["messages"])

    tight = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": full_prompt_tokens - 5})
    monkeypatch.setattr(lean, "get_settings", lambda: tight)
    left_resp = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["TBX-1"], ["TBX-2"]],
        "collection_complete": True,
        "field_support": {"pressure": [1, 2]},
        "auxiliary_claims": [],
    }
    right_resp = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["TBX-3"], ["TBX-4"]],
        "collection_complete": False,
        "field_support": {"pressure": [1, 2]},
        "auxiliary_claims": [],
    }
    _mock_review_http(monkeypatch, [left_resp, right_resp])

    merged = await lean.review_lean_claims(p, full_draft, trace={})
    assert merged.collection_complete is False
    assert merged.field_support == {"pressure": [1, 2, 3, 4]}


@pytest.mark.asyncio
async def test_review_splits_on_severely_starved_output_headroom(monkeypatch) -> None:
    p, full_draft = _make_split_fixture()
    full_ok = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [["TBX-1"], ["TBX-2"], ["TBX-3"], ["TBX-4"]],
        "field_support": {"pressure": [1, 2, 3, 4]},
        "auxiliary_claims": [],
    }
    probe = _mock_review_http(monkeypatch, [full_ok])
    base_settings = lean.get_settings()
    roomy = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": 50000})
    monkeypatch.setattr(lean, "get_settings", lambda: roomy)
    await lean.review_lean_claims(p, full_draft, trace={})
    full_prompt_tokens = lean._estimated_prompt_tokens(probe[0][1]["messages"])

    # Output headroom of 200 (< min_review // 2) triggers split without prompt overflow.
    starved = SimpleNamespace(**{**base_settings.model_dump(), "ollama_num_ctx": full_prompt_tokens + 200})
    monkeypatch.setattr(lean, "get_settings", lambda: starved)
    left_resp = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["TBX-1"], ["TBX-2"]],
        "field_support": {"pressure": [1, 2]},
        "auxiliary_claims": [],
    }
    right_resp = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["TBX-3"], ["TBX-4"]],
        "field_support": {"pressure": [1, 2]},
        "auxiliary_claims": [],
    }
    captured = _mock_review_http(monkeypatch, [left_resp, right_resp])

    trace: dict = {}
    merged = await lean.review_lean_claims(p, full_draft, trace=trace)
    assert len(captured) == 2
    assert any(b.get("status") == "split_batched" for b in trace["lean_budget"])
    assert merged.field_support == {"pressure": [1, 2, 3, 4]}
