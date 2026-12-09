import pytest
from tests.test_lean_answer import planned, reviewer
import asyncio
import json
from dataclasses import replace

import httpx

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.evidence_slots import RepairTrace
from app.services.grounded_answer import grounded_trace_metadata
from app.services import lean_answer as lean


def _strict_count_plan(source: str, query: str):
    value = planned(source, query=query)
    return replace(
        value,
        plan=replace(
            value.plan,
            answer_spec=AnswerSpecification(AnswerShape.SCALAR, operation="count"),
        ),
    )


def _count_draft(*, quote: str, claim: str, items: list[str], reference: int = 1) -> str:
    return json.dumps({
        "evidence": [{"source": 1, "span_id": "s1.b1", "quote": quote}],
        "claims": [{
            "text": claim,
            "evidence": [reference],
            "derivation": {"operation": "count", "items": items},
        }],
        "status": "answered",
        "missing_fields": [],
    })


def _mock_generation_transport(monkeypatch, responses):
    requests = []
    remaining = list(responses)

    async def respond(request):
        requests.append(json.loads(request.content))
        item = remaining.pop(0)
        if callable(item):
            item = await item()
        return httpx.Response(200, json=item)

    transport = httpx.MockTransport(respond)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        lean.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    return requests


@pytest.mark.asyncio
async def test_truncation_gets_one_concise_retry_with_private_partial_and_strict_count(
    monkeypatch,
):
    source = "Approved warehouse bins: Amber, Birch, Cedar."
    partial = '{"evidence":[{"source":1,"quote":"Approved warehouse bins: Amber'
    complete = _count_draft(
        quote=source,
        claim="There are 3 approved warehouse bins.",
        items=["Amber", "Birch", "Cedar"],
    )
    calls = _mock_generation_transport(monkeypatch, [
        {
            "message": {"content": partial},
            "done_reason": "length",
            "prompt_eval_count": 101,
            "eval_count": 2048,
        },
        {
            "message": {"content": complete},
            "done_reason": "stop",
            "prompt_eval_count": 118,
            "eval_count": 91,
        },
    ])
    plan = _strict_count_plan(source, "How many approved warehouse bins are listed?")
    trace = {}

    raw = await lean.generate_lean_response(plan, trace=trace)

    assert raw == complete
    assert len(calls) == 2
    assert [call["options"]["num_predict"] for call in calls] == [2048, 2048]
    assert calls[1]["messages"][-1]["content"] == lean._CONCISE_REGENERATION_INSTRUCTION
    assert partial not in json.dumps(calls[1]["messages"])
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "truncation"}
    assert trace["_lean_private_generation"][0] == {
        "stage": "generation",
        "finish_reason": "length",
        "output": partial,
        "partial_output": partial,
    }
    assert partial not in json.dumps(trace["lean_ollama"])

    public = grounded_trace_metadata(
        plan,
        claim_answer=None,
        repair_trace=RepairTrace(),
        generation_trace=trace,
    )
    assert "_lean_private_generation" not in public
    assert partial not in json.dumps(public)

    accepted = await lean.finalize_lean_response(raw, plan, review_fn=reviewer(True, items_supported=[[True]*3]))
    assert accepted.answer is not None and "3 approved warehouse bins" in accepted.answer
    incomplete = await lean.finalize_lean_response(
        raw, plan, review_fn=reviewer(True, complete=False, items_supported=[[True]*3]),
    )
    assert incomplete.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_zero_reference_gets_one_fact_preserving_protocol_repair_for_lab_count(
    monkeypatch,
):
    source = "Validated assay markers: cobalt, neon."
    malformed = _count_draft(
        quote=source,
        claim="There are 2 validated assay markers.",
        items=["cobalt", "neon"],
        reference=0,
    )
    repaired = _count_draft(
        quote=source,
        claim="There are 2 validated assay markers.",
        items=["cobalt", "neon"],
        reference=1,
    )
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": malformed}, "done_reason": "stop", "eval_count": 80},
        {"message": {"content": repaired}, "done_reason": "stop", "eval_count": 82},
    ])
    plan = _strict_count_plan(source, "How many validated assay markers are listed?")
    trace = {}

    raw = await lean.generate_lean_response(plan, trace=trace)

    assert raw == repaired
    assert len(calls) == 2
    assert [call["options"]["num_predict"] for call in calls] == [2048, 2048]
    assert calls[1]["messages"][-1]["content"] == lean._PROTOCOL_REPAIR_INSTRUCTION
    assert trace["lean_generation_retry"] == {"attempted": True, "reason": "protocol"}
    result = await lean.finalize_lean_response(raw, plan, review_fn=reviewer(True, items_supported=[[True]*2]))
    assert result.answer is not None and "2 validated assay markers" in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["protocol", "truncation"])
async def test_non_language_repair_preserves_valid_wrong_language_draft(monkeypatch, reason):
    source = "Validated assay markers: cobalt, neon."
    facts = dict(quote=source, claim="There are two validated assay markers.", items=["cobalt", "neon"])
    repaired = _count_draft(**facts)
    first = (
        {"message": {"content": _count_draft(**facts, reference=0)}, "done_reason": "stop"}
        if reason == "protocol" else {"message": {"content": '{"evidence":['}, "done_reason": "length"}
    )
    calls = _mock_generation_transport(monkeypatch, [
        first, {"message": {"content": repaired}, "done_reason": "stop"},
    ])
    plan = _strict_count_plan(source, "มีสารที่ผ่านการตรวจสอบกี่ชนิด")
    trace = {}
    assert await lean.generate_lean_response(plan, trace=trace) == repaired
    assert len(calls) == 2
    assert trace["lean_language_source"] == "legacy_script"
    assert trace["lean_retry"] == {"attempts": 1, "reason": reason, "recovered": True}
    assert "lean_error_code" not in trace


@pytest.mark.asyncio
async def test_protocol_repair_that_expands_facts_fails_closed_without_third_call(monkeypatch):
    source = "Validated assay markers: cobalt, neon."
    malformed = _count_draft(
        quote=source,
        claim="There are 2 validated assay markers.",
        items=["cobalt", "neon"],
        reference=0,
    )
    expanded = _count_draft(
        quote=source,
        claim="There are 3 validated assay markers.",
        items=["cobalt", "neon", "xenon"],
        reference=1,
    )
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": malformed}, "done_reason": "stop"},
        {"message": {"content": expanded}, "done_reason": "stop"},
    ])
    trace = {}

    raw = await lean.generate_lean_response(
        _strict_count_plan(source, "How many validated assay markers are listed?"),
        trace=trace,
    )

    assert raw == ""
    assert len(calls) == 2
    assert trace["lean_error_code"] == "lean_protocol_repair_changed_facts"


@pytest.mark.asyncio
async def test_truncation_retry_with_bad_protocol_uses_shared_single_retry(monkeypatch):
    source = "Approved warehouse bins: Amber, Birch, Cedar."
    invalid_second = _count_draft(
        quote=source,
        claim="There are 3 approved warehouse bins.",
        items=["Amber", "Birch", "Cedar"],
        reference=0,
    )
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": "cut off"}, "done_reason": "length"},
        {"message": {"content": invalid_second}, "done_reason": "stop"},
    ])
    trace = {}

    raw = await lean.generate_lean_response(
        _strict_count_plan(source, "How many approved warehouse bins are listed?"),
        trace=trace,
    )

    assert raw == ""
    assert len(calls) == 2
    assert trace["lean_error_code"] == "lean_invalid_reference_protocol"


@pytest.mark.asyncio
async def test_two_generation_attempts_share_one_overall_deadline(monkeypatch):
    source = "Approved warehouse bins: Amber, Birch, Cedar."

    async def blocks_past_remaining_deadline():
        await asyncio.sleep(0.05)
        return {"message": {"content": "unreachable"}, "done_reason": "stop"}

    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": "cut off"}, "done_reason": "length"},
        blocks_past_remaining_deadline,
    ])
    assert lean._LEAN_GENERATION_TIMEOUT_SECONDS == 120.0
    monkeypatch.setattr(lean, "_LEAN_GENERATION_TIMEOUT_SECONDS", 0.01)
    trace = {}

    raw = await lean.generate_lean_response(
        _strict_count_plan(source, "How many approved warehouse bins are listed?"),
        trace=trace,
    )

    assert raw == ""
    assert len(calls) == 2
    assert trace["lean_error_code"] == "lean_generation_timeout"


