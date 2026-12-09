"""Synthetic unit and E2E tests for RSI Iteration 1 improvements:
- LEAN_REVIEW_UNCITED_SOURCE_COMPACTION
- LEAN_CONCISE_SELF_CONTAINED_CLAIM
- CROSS_LINGUAL_DRAFT_THAI_COMMON_NOUN_ENTITY
- PLANNER_EMPTY_NON_EXCLUDED_STUB_REPAIR
"""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import httpx
import pytest

from app.services import lean_answer as lean
from app.services import semantic_query_planner as planner
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_semantic_query_planner import (
    READY_DOCUMENT,
    _planner_settings,
    _planner_wire_payload,
)


@pytest.mark.asyncio
async def test_review_budget_prunes_uncited_sources_while_preserving_cited_quotes(
    monkeypatch,
) -> None:
    cited_src = "Pump Nozzle Spec\n\nNormal feedwater flow rate is 45 L/min."
    uncited_src = "Unreferenced appendix table entry " * 260
    base = planned(cited_src, uncited_src, query="What is the normal feedwater flow rate?")
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("flow", "Normal flow rate", True),),
        scope={"subject": "draft policy"},
        allow_partial=False,
        response_language="en",
    )
    p = replace(base, plan=replace(base.plan, answer_spec=spec))
    resolved_draft = lean.LeanDraft(
        evidence=[
            lean.LeanQuote(source=1, quote="Normal feedwater flow rate is 45 L/min."),
            lean.LeanQuote(source=2, quote="Unreferenced appendix table entry"),
        ],
        claims=[
            lean.LeanClaim(
                text="Normal feedwater flow rate is 45 L/min.",
                evidence=[1],
            )
        ],
        status="answered",
        missing_fields=[],
    )
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "field_support": {"flow": [1]},
        "auxiliary_claims": [],
    }
    captured: list[dict] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(review)}, "done": True})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    base_settings = lean.get_settings()
    roomy_settings = SimpleNamespace(
        **{
            **base_settings.model_dump(),
            "ollama_num_ctx": 50000,
            "rag_lean_output_tokens": 512,
        }
    )
    monkeypatch.setattr(lean, "get_settings", lambda: roomy_settings)
    await lean.review_lean_claims(p, resolved_draft, trace={})
    roomy_prompt_tokens = lean._estimated_prompt_tokens(captured.pop(0)["messages"])

    tight_settings = SimpleNamespace(
        **{
            **base_settings.model_dump(),
            "ollama_num_ctx": roomy_prompt_tokens + 100,
            "rag_lean_output_tokens": 512,
        }
    )
    monkeypatch.setattr(lean, "get_settings", lambda: tight_settings)

    trace: dict = {}
    verdict = await lean.review_lean_claims(p, resolved_draft, trace=trace)

    assert verdict.supported == [True]
    assert len(captured) == 1
    assert trace["lean_budget"][-1]["status"] == "adjusted"
    assert trace["lean_budget"][-1]["removed_uncited_sources"] == 1
    sent = json.loads(captured[0]["messages"][-1]["content"])
    assert [s["source"] for s in sent["request"]["sources"]] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claim_entity", "expect_pass"),
    [
        ("หัวฉีดแรงดันสูง", True),
        ("บริษัท เบต้าเอ็นจิเนียริ่ง", False),
    ],
)
async def test_draft_thai_common_noun_entity_over_english_passes_while_proper_noun_rejects(
    monkeypatch, claim_entity: str, expect_pass: bool
) -> None:
    source = "Pump Nozzle Spec\n\nA high-pressure nozzle delivers 60 bar."
    query = "หัวฉีดทำงานที่แรงดันเท่าไร"
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=(RequestedField("pressure", "Operating pressure", True),),
        scope={},
        allow_partial=False,
        response_language="th",
    )
    p = replace(base, plan=replace(base.plan, standalone_query=query, answer_spec=spec))
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": f"{claim_entity} ทำงานที่แรงดัน 60 บาร์",
                "spans": ["s1.b1", "s1.b2"],
                "entities": [claim_entity],
            }
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "field_support": {"pressure": [1]},
        "auxiliary_claims": [],
    }
    mocked = (
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ]
        if expect_pass
        else [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
        ]
    )
    requests = _mock_generation_transport(monkeypatch, mocked)

    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)

    assert len(requests) == 2
    if expect_pass:
        assert out.outcome == AnswerOutcome.ANSWERED
        assert "60" in out.answer
    else:
        assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
        assert out.rejection_reason == "lean_unsupported_entity"


@pytest.mark.asyncio
async def test_constraint_repair_allows_dropping_non_excluded_empty_stub_only(
    monkeypatch,
) -> None:
    kept = {
        "kind": "threshold",
        "key": "minimum_flow",
        "value": "12",
        "description": "minimum flow",
        "excluded": False,
    }
    empty_stub = {
        "kind": "period",
        "key": "shift",
        "value": "",
        "description": "work shift",
        "excluded": False,
    }
    original = _planner_wire_payload(qualifiers=[kept, empty_stub])
    cleaned = _planner_wire_payload(qualifiers=[kept])

    requests: list[dict] = []
    responses = [
        {"message": {"content": json.dumps(original)}},
        {"message": {"content": json.dumps(cleaned)}},
    ]

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(planner, "get_settings", lambda: _planner_settings())
    monkeypatch.setattr(
        planner.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )

    decision = await planner.plan_semantic_query(
        user_query="What is the minimum flow?",
        previous_query=None,
        authorized_documents=(READY_DOCUMENT,),
    )

    assert len(requests) == 2
    assert decision.planner_retry is not None and decision.planner_retry["recovered"] is True
    assert [(q.key, q.value) for q in decision.qualifiers] == [("minimum_flow", "12")]


def test_constraint_repair_still_blocks_dropping_populated_or_excluded_constraint() -> None:
    populated = {
        "kind": "threshold",
        "key": "minimum_flow",
        "value": "12",
        "description": "minimum flow",
        "excluded": False,
    }
    excluded_empty = {
        "kind": "period",
        "key": "shift",
        "value": "",
        "description": "work shift",
        "excluded": True,
    }
    original = _planner_wire_payload(qualifiers=[populated, excluded_empty])
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            _planner_wire_payload(qualifiers=[populated]),
            label="qualifiers",
        )
    with pytest.raises(planner.SemanticPlannerError, match="constraint_repair_changed_existing_data"):
        planner._validate_constraint_repair(
            original,
            _planner_wire_payload(qualifiers=[excluded_empty]),
            label="qualifiers",
        )


def test_generation_prompt_keeps_concise_self_contained_guidance() -> None:
    p = planned("Pump-4 discharge pressure is 32 psi.", query="What is Pump-4 discharge pressure?")
    prompt = lean._generation_prompt(p)
    assert "concisely as a clear, self-contained statement" in prompt
