"""Synthetic E2E tests for cross-section entity attribution guard.

Failure class: CROSS_SECTION_ENTITY_ATTRIBUTION
When a single parent contains >=2 explicit sections with distinct model/entity
identifiers, a claim must never attribute Section A's value to Section B (either
by stitching Section A body + Section B heading, naming Entity B in the claim,
or omitting Entity B while the query explicitly targets Entity B).
"""
from __future__ import annotations

import json

import pytest

from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import generate_lean_response
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


_TH_EN_TWO_SECTION_SOURCE = (
    "Section 1 Pump Alpha-10\n\n"
    "For coastal depots: flush inlet filter every 18 hours.\n\n"
    "Section 2 Pump Alpha-20\n\n"
    "Inspect exterior flange bolts before startup."
)

_EN_TWO_SECTION_POS_SOURCE = (
    "Subsection 3.1 Valve V-11\n\n"
    "Operate at 14 bar nominal pressure.\n\n"
    "Subsection 3.2 Requirements for Valve V-22\n\n"
    "During frost purge cycles, maintain 6.5 bar for 35 minutes."
)


@pytest.mark.asyncio
async def test_rejects_cross_section_stitching_and_wrong_entity_naming(monkeypatch):
    p = planned(
        _TH_EN_TWO_SECTION_SOURCE,
        query="สำหรับปั๊ม Pump Alpha-20 ในเขตชายฝั่ง ต้องล้างไส้กรองทุกกี่ชั่วโมง?",
    )
    draft_stitched = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "สำหรับปั๊ม Pump Alpha-20 ต้องล้างไส้กรองทุก 18 ชั่วโมง",
                "spans": ["s1.b2", "s1.b3"],
                "entities": ["Pump Alpha-20"],
            },
        ],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_stitched)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_cross_section_entity_mismatch"


@pytest.mark.asyncio
async def test_rejects_omitted_entity_claim_citing_sibling_section(monkeypatch):
    p = planned(
        "หมวดที่ 1 เตาอบ Kiln-R1\n\n"
        "สำหรับห้องชื้นสูง: ตั้งอุณหภูมิที่ 88 องศาเซลเซียส\n\n"
        "หมวดที่ 2 ข้อกำหนดเตาอบ Kiln-R2\n\n"
        "ทำความสะอาดหัวเผาก่อนเปิดใช้งานทุกครั้ง",
        query="ข้อกำหนดเตาอบ Kiln-R2 สำหรับห้องชื้นสูง ต้องตั้งอุณหภูมิกี่องศาเซลเซียส?",
    )
    draft_omitted_entity = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "สำหรับห้องชื้นสูง ต้องตั้งอุณหภูมิที่ 88 องศาเซลเซียส",
                "spans": ["s1.b2"],
                "entities": [],
            },
        ],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_omitted_entity)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_cross_section_entity_mismatch"


@pytest.mark.asyncio
async def test_allows_correct_target_section_citation(monkeypatch):
    p = planned(
        _EN_TWO_SECTION_POS_SOURCE,
        query="Under Valve V-22 frost purge requirements, what pressure and duration apply?",
    )
    good_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Under Valve V-22 frost purge cycles, maintain 6.5 bar for 35 minutes.",
                "spans": ["s1.b3", "s1.b4"],
                "entities": ["V-22"],
            },
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Valve V-22", "6.5 bar", "35 minutes"]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(good_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert "6.5" in out.answer and "35" in out.answer


@pytest.mark.asyncio
async def test_allows_multi_section_comparison_when_query_targets_both_entities(monkeypatch):
    p = planned(
        "Section 1 Turbine T-101\n\nNominal output is 40 MW.\n\n"
        "Section 2 Turbine T-202\n\nNominal output is 65 MW.",
        query="Compare the nominal output of Turbine T-101 and Turbine T-202.",
    )
    comp_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Turbine T-101 nominal output is 40 MW.", "spans": ["s1.b2"], "entities": ["T-101"]},
            {"text": "Turbine T-202 nominal output is 65 MW.", "spans": ["s1.b4"], "entities": ["T-202"]},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["T-101"], ["T-202"]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(comp_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert "40 MW" in out.answer and "65 MW" in out.answer


_IDENTICAL_WORDING_STUDIOS = (
    "Section 1 Studio A-1\n\n"
    "Bookings are held for six days.\n\n"
    "Section 2 Studio B-2\n\n"
    "Bookings are held for six days."
)


@pytest.mark.asyncio
async def test_identical_body_wording_resolves_via_span_offsets_without_false_rejection(monkeypatch):
    p = planned(
        _IDENTICAL_WORDING_STUDIOS,
        query="For Studio B-2, how long are bookings held?",
    )
    good_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Studio B-2 bookings are held for six days.",
                "spans": ["s1.b3", "s1.b4"],
                "entities": ["Studio B-2"],
            },
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Studio B-2", "six days"]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(good_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert "six days" in out.answer


@pytest.mark.asyncio
async def test_identical_body_wording_still_rejects_wrong_section_span(monkeypatch):
    p = planned(
        _IDENTICAL_WORDING_STUDIOS,
        query="For Studio B-2, how long are bookings held?",
    )
    wrong_section_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "Studio B-2 bookings are held for six days.",
                "spans": ["s1.b2", "s1.b3"],
                "entities": ["Studio B-2"],
            },
        ],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(wrong_section_draft)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_cross_section_entity_mismatch"
