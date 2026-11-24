"""Synthetic tests for Commit 31: quality-retry schema/truncation fallback & 24-claim capacity.

Failure classes covered (no evaluation data):
1. RETRY_PROTOCOL_CRASH_DROPS_VALID_DRAFT (optional quality retries returning >2000-char claims or truncated JSON fall back to valid Draft 1 instead of crashing with lean_invalid_schema / lean_output_truncated; fatal protocol retries still raise).
2. CLAIM_CAPACITY_TRUNCATION_AT_18_AND_20 (CLAIM_CAPACITY=24 and rag_lean_max_claims=24 allow 22-claim drafts/reviews end-to-end).
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.core.config import Settings
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import _generation_schema, generate_lean_response
from app.services.lean_verification import CLAIM_CAPACITY
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
async def test_quality_retry_schema_length_error_falls_back_to_valid_draft(monkeypatch):
    source = (
        "Solar Pump X1 flow rate is 40 L/min.\n\n"
        "Operating potential: 24 VDC.\n\n"
        "Warranty period is 3 years."
    )
    query = "What are the flow rate, operating voltage, and warranty period of Solar Pump X1?"
    p = planned(source, query=query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORD,
                operation="extract",
                cardinality="one",
                allow_partial=True,
                requested_fields=(
                    RequestedField("flow_rate", "Flow rate", True),
                    RequestedField("voltage", "Operating voltage", True),
                    RequestedField("warranty", "Warranty period", True),
                ),
            ),
        ),
    )
    # Claim 1 passes deterministically; Claim 2 triggers missing_numeric_span retry
    # because 24V DC sits in s1.b2 while Claim 2 cites s1.b1.
    draft1 = {
        "status": "partial",
        "missing_fields": ["warranty"],
        "claims": [
            {"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
            {"text": "Voltage rating is 24V DC.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
        ],
    }
    oversized_retry = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "A" * 2050, "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Solar Pump X1"]],
        "field_support": {"flow_rate": [1], "voltage": [], "warranty": []},
        "auxiliary_claims": [],
        "auxiliary_drops": [],
        "absence_drops": [],
    }
    requests = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft1)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(oversized_retry)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace["lean_retry"]["fallback_from_degraded_retry"] is True
    assert trace["lean_retry"]["fallback_error_code"] == "lean_invalid_schema"
    assert requests[0]["format"]["properties"]["claims"]["maxItems"] == 24

    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.PARTIAL
    assert "40 L/min" in outcome.answer
    assert outcome.rejection_reason is None


@pytest.mark.asyncio
async def test_quality_retry_truncation_falls_back_to_valid_draft(monkeypatch):
    source = (
        "Pump B capacity is 60 L/min.\n\n"
        "Operating pressure is 5 bar."
    )
    p = planned(source, query="What are the capacity and operating pressure of Pump B?")
    draft1 = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Pump B capacity is 60 L/min.", "spans": ["s1.b1"], "entities": ["Pump B"]},
            {"text": "Operating pressure is 5 bar.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft1)}, "done": True, "done_reason": "stop"},
            {"message": {"content": '{"status":"answered","claims":[{"text":"partial'}, "done": True, "done_reason": "length"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace["lean_retry"]["fallback_from_degraded_retry"] is True
    assert trace["lean_retry"]["fallback_error_code"] == "lean_output_truncated"
    parsed = json.loads(raw)
    assert parsed["claims"][0]["text"] == "Pump B capacity is 60 L/min."


@pytest.mark.asyncio
async def test_protocol_repair_failure_still_raises_invalid_schema(monkeypatch):
    source = "Pump C weight is 12 kg."
    p = planned(source, query="What is the weight of Pump C?")
    bad_ref_draft = {
        "evidence": [{"source": 1, "quote": "Pump C weight is 12 kg."}],
        "claims": [{"text": "Pump C weight is 12 kg.", "evidence": [9]}],
        "status": "answered",
        "missing_fields": [],
    }
    bad_retry = {
        "evidence": [{"source": 1, "quote": "Pump C weight is 12 kg."}],
        "claims": [{"text": "X" * 2050, "evidence": [1]}],
        "status": "answered",
        "missing_fields": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(bad_ref_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(bad_retry)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert raw == ""
    assert trace["lean_error_code"] == "lean_invalid_schema"
    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.SYSTEM_ERROR
    assert outcome.rejection_reason == "lean_invalid_schema"


@pytest.mark.asyncio
async def test_22_claim_draft_and_review_pass_end_to_end(monkeypatch):
    items = [f"Station {i} backup limit is {10 + i} minutes." for i in range(1, 23)]
    source = "\n\n".join(items)
    query = "List all 22 station backup limits."
    p = planned(source, query=query)
    p = replace(
        p,
        plan=replace(
            p.plan,
            answer_spec=AnswerSpecification(
                answer_shape=AnswerShape.RECORDS,
                operation="extract",
                cardinality="many",
                allow_partial=False,
            ),
        ),
    )
    assert CLAIM_CAPACITY == 24
    assert Settings().rag_lean_max_claims == 24
    schema = _generation_schema((), source_count=1, unit_ids=tuple(f"s1.b{i}" for i in range(1, 23)), direct_spans=True)
    assert schema["properties"]["claims"]["maxItems"] == 24

    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": f"Station {i} backup limit is {10 + i} minutes.", "spans": [f"s1.b{i}"], "entities": [f"Station {i}"]}
            for i in range(1, 23)
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True] * 22,
        "entity_mentions": [[f"Station {i}"] for i in range(1, 23)],
        "collection_complete": True,
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.ANSWERED
    assert outcome.rejection_reason is None
    assert "Station 22 backup limit is 32 minutes." in outcome.answer
