"""Synthetic E2E and unit tests for cross-lingual translated measurement scalars.

Failure class: CROSS_LINGUAL_MEASUREMENT_SCALAR_FALSE_ENTITY_DROP
When a cross-lingual draft or semantic review emits a translated numeric
scalar+unit phrase (e.g. ``"42 tons"`` grounded in Thai ``"42 ตัน"``) inside
``claim.entities`` or ``entity_mentions``, deterministic verification must
accept it when both numeric grounding and unit vocabulary match, while still
rejecting altered numbers and non-unit identifiers.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import generate_lean_response
from app.services.lean_verification import is_cross_lingual_measurement_scalar
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


def _record_plan(source: str, query: str, fields: list[tuple[str, str]], *, resp_lang: str = "en"):
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORD,
        operation="extract",
        cardinality="one",
        requested_fields=tuple(RequestedField(k, d, True) for k, d in fields),
        scope={},
        allow_partial=False,
        response_language=resp_lang,
    )
    return replace(base, plan=replace(base.plan, answer_spec=spec))


def test_is_cross_lingual_measurement_scalar_unit_boundaries() -> None:
    thai_src = "ถังเก็บเมล็ดพืชมีความจุ 42 ตัน และระยะเวลาสำรอง 90 นาที"
    assert is_cross_lingual_measurement_scalar("42 tons", [thai_src]) is True
    assert is_cross_lingual_measurement_scalar("90 minutes", [thai_src]) is True
    assert is_cross_lingual_measurement_scalar("18 millimeters", ["ระยะยุบตัวไม่เกิน 18 มิลลิเมตร"]) is True
    assert is_cross_lingual_measurement_scalar("150 liters", ["ความจุสุทธิ 150 ลิตร"]) is True

    # Negative / adversarial cases
    assert is_cross_lingual_measurement_scalar("99 tons", [thai_src]) is False
    assert is_cross_lingual_measurement_scalar("Reactor-42", [thai_src]) is False
    assert is_cross_lingual_measurement_scalar("Standard 42", [thai_src]) is False
    assert is_cross_lingual_measurement_scalar("42", [thai_src]) is False
    assert is_cross_lingual_measurement_scalar("42 ตัน", [thai_src]) is False
    assert is_cross_lingual_measurement_scalar("42 tons", ["Capacity is 42 tons."]) is False


@pytest.mark.asyncio
async def test_en_on_th_measurement_entities_in_draft_and_review_pass_e2e(monkeypatch) -> None:
    source = (
        "คู่มือถังหมักชีวภาพ BioTank-M2\n\n"
        "ความจุใช้งานสูงสุดของถังคือ 42 ตัน และต้องกวนผสมต่อเนื่องนาน 90 นาที"
    )
    p = _record_plan(
        source,
        "What are the maximum capacity and mixing duration of BioTank-M2?",
        [("capacity", "Maximum capacity"), ("duration", "Mixing duration")],
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "BioTank-M2 has a maximum capacity of 42 tons.", "spans": ["s1.b1", "s1.b2"], "entities": ["BioTank-M2", "42 tons"]},
            {"text": "BioTank-M2 requires continuous mixing for 90 minutes.", "spans": ["s1.b1", "s1.b2"], "entities": ["BioTank-M2", "90 minutes"]},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["BioTank-M2", "42 tons"], ["BioTank-M2", "90 minutes"]],
        "field_support": {"capacity": [1], "duration": [2]},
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
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert out.rejection_reason is None
    assert "42 tons" in out.answer and "90 minutes" in out.answer


@pytest.mark.asyncio
async def test_en_on_th_volume_and_deflection_measurement_mentions_pass_e2e(monkeypatch) -> None:
    source = (
        "สเปกเครื่องกรองน้ำ BrineFilter-Q8\n\n"
        "ถังพักมีปริมาตร 150 ลิตร และระยะยุบตัวสายพานต้องไม่เกิน 18 มิลลิเมตร"
    )
    p = _record_plan(
        source,
        "What are the holding volume and belt deflection limit for BrineFilter-Q8?",
        [("volume", "Holding volume"), ("deflection", "Belt deflection limit")],
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "BrineFilter-Q8 has a holding volume of 150 liters.", "spans": ["s1.b1", "s1.b2"], "entities": ["BrineFilter-Q8", "150 liters"]},
            {"text": "BrineFilter-Q8 belt deflection must not exceed 18 millimeters.", "spans": ["s1.b1", "s1.b2"], "entities": ["BrineFilter-Q8", "18 millimeters"]},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["BrineFilter-Q8", "150 liters"], ["BrineFilter-Q8", "18 millimeters"]],
        "field_support": {"volume": [1], "deflection": [2]},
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
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert out.rejection_reason is None
    assert "150 liters" in out.answer and "18 millimeters" in out.answer


@pytest.mark.asyncio
async def test_en_on_th_wrong_quantity_measurement_still_rejected(monkeypatch) -> None:
    source = "ความจุใช้งานสูงสุดของถัง BioTank-M2 คือ 42 ตัน"
    p = _record_plan(
        source,
        "What is the maximum capacity of BioTank-M2?",
        [("capacity", "Maximum capacity")],
    )
    draft_wrong_num = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "BioTank-M2 has a maximum capacity of 99 tons.", "spans": ["s1.b1"], "entities": ["99 tons"]},
        ],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_wrong_num)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_wrong_num)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
async def test_en_on_th_non_unit_identifier_with_matching_number_still_rejected(monkeypatch) -> None:
    source = "ความจุใช้งานสูงสุดของถังคือ 42 ตัน"
    p = _record_plan(
        source,
        "What is the maximum capacity of the storage tank?",
        [("capacity", "Maximum capacity")],
    )
    draft_fake_id = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Batch 42 has a maximum capacity of 42 tons.", "spans": ["s1.b1"], "entities": ["42 tons"]},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Batch 42", "42 tons"]],
        "field_support": {"capacity": [1]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_fake_id)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
async def test_review_auxiliary_field_support_overlap_recovers_on_retry(monkeypatch) -> None:
    source = (
        "Pump Unit V4 Technical Note\n\n"
        "Nominal flow rate is 60 L/min. Painted housing uses industrial gray epoxy."
    )
    p = _record_plan(
        source,
        "What is the nominal flow rate of Pump Unit V4?",
        [("flow", "Nominal flow rate")],
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Pump Unit V4 has a nominal flow rate of 60 L/min.", "spans": ["s1.b1", "s1.b2"], "entities": ["Pump Unit V4"]},
            {"text": "Pump Unit V4 painted housing uses industrial gray epoxy.", "spans": ["s1.b1", "s1.b2"], "entities": ["Pump Unit V4"]},
        ],
    }
    conflicting_review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["Pump Unit V4"], ["Pump Unit V4"]],
        "field_support": {"flow": [1]},
        "auxiliary_claims": [1, 2],
    }
    clean_review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["Pump Unit V4"], ["Pump Unit V4"]],
        "field_support": {"flow": [1]},
        "auxiliary_claims": [2],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(conflicting_review)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(clean_review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert out.rejection_reason is None
    assert "60 L/min" in out.answer
    assert "epoxy" not in out.answer
    assert trace["lean_review_retry"] == {
        "reason": "auxiliary_field_support_overlap",
        "overlap": [1],
        "recovered": True,
    }


@pytest.mark.asyncio
async def test_review_auxiliary_field_support_overlap_unrecovered_still_fails_closed(monkeypatch) -> None:
    source = (
        "Pump Unit V4 Technical Note\n\n"
        "Nominal flow rate is 60 L/min."
    )
    p = _record_plan(
        source,
        "What is the nominal flow rate of Pump Unit V4?",
        [("flow", "Nominal flow rate")],
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Pump Unit V4 has a nominal flow rate of 60 L/min.", "spans": ["s1.b1", "s1.b2"], "entities": ["Pump Unit V4"]},
        ],
    }
    conflicting_review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Pump Unit V4"]],
        "field_support": {"flow": [1]},
        "auxiliary_claims": [1],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(conflicting_review)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(conflicting_review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.SYSTEM_ERROR
    assert out.rejection_reason == "lean_review_malformed_response"
    assert trace["lean_review_retry"] == {
        "reason": "auxiliary_field_support_overlap",
        "overlap": [1],
        "recovered": False,
    }
