"""Synthetic E2E tests for cross-lingual enumerated list coverage in lean finalization.

Failure class: CROSS_LINGUAL_ENUMERATED_LIST_OVER_REJECTION
When a collection query translates all items of an enumerated span cleanly
without copying source-language phrasing or explicit ordinal prefixes, post-review
completeness must accept it when `collection_complete=True` and every item
(including all numeric anchors) maps 1-to-1 to distinct claims, while still
rejecting genuine omissions or dropped numbers.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import generate_lean_response
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


def _collection_plan(source: str, query: str, field_key: str, field_desc: str, *, resp_lang: str):
    base = planned(source, query=query)
    spec = AnswerSpecification(
        answer_shape=AnswerShape.RECORDS,
        operation="extract",
        cardinality="all",
        requested_fields=(RequestedField(field_key, field_desc, True),),
        scope={},
        allow_partial=True,
        response_language=resp_lang,
    )
    return replace(base, plan=replace(base.plan, answer_spec=spec))


@pytest.mark.asyncio
async def test_en_list_translated_cleanly_to_thai_passes_with_collection_complete(monkeypatch):
    source = (
        "Substation Vault Safety Protocols\n"
        "(1) Exhaust blowers must sustain 14 air changes per hour.\n"
        "(2) Emergency showers must sit within 9 meters of each panel.\n"
        "(3) Dielectric mats rated to 1,500 V must cover the walkway.\n"
        "(4) Open arcing work without isolation lockouts is forbidden."
    )
    p = _collection_plan(
        source,
        "ข้อกำหนดความปลอดภัยห้องหม้อแปลงมีครบทั้ง 4 ข้อใดบ้าง?",
        "safety_protocols",
        "All four safety protocols",
        resp_lang="th",
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "พัดลมดูดอากาศต้องหมุนเวียน 14 รอบต่อชั่วโมง", "spans": ["s1.b1"], "entities": []},
            {"text": "ฝักบัวฉุกเฉินต้องติดตั้งในระยะ 9 เมตรจากแผงไฟ", "spans": ["s1.b1"], "entities": []},
            {"text": "แผ่นยางฉนวนต้องทนแรงดัน 1,500 โวลต์ตามทางเดิน", "spans": ["s1.b1"], "entities": []},
            {"text": "ห้ามทำงานที่เกิดประกายไฟโดยไม่มีตัวล็อกตัดวงจร", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [[], [], [], []],
        "collection_complete": True,
        "field_support": {"safety_protocols": [1, 2, 3, 4]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert out.rejection_reason is None
    assert "14" in out.answer and "9" in out.answer and "1,500" in out.answer


@pytest.mark.asyncio
async def test_th_list_translated_cleanly_to_english_passes_with_collection_complete(monkeypatch):
    source = (
        "รายการตรวจรับเครื่องอัดลม Rotor-9\n"
        "(1) ทดสอบแรงดันถังพักต้องไม่ต่ำกว่า 11 บาร์\n"
        "(2) ตรวจระดับน้ำมันหล่อลื่นให้อยู่กึ่งกลางช่องมอง\n"
        "(3) ทดสอบวาล์วนิรภัยเปิดระบายที่ 13.5 บาร์\n"
        "(4) วัดความดังเสียงรอบเครื่องไม่เกิน 82 เดซิเบล"
    )
    p = _collection_plan(
        source,
        "List all four commissioning checks for Rotor-9.",
        "checks",
        "All four commissioning checks",
        resp_lang="en",
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Receiver tank pressure test must hold at least 11 bar.", "spans": ["s1.b1"], "entities": []},
            {"text": "Lubricant level must sit centered in the sight glass.", "spans": ["s1.b1"], "entities": []},
            {"text": "Safety relief valve must vent at 13.5 bar.", "spans": ["s1.b1"], "entities": []},
            {"text": "Perimeter acoustic reading must not exceed 82 dB.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [[], [], [], []],
        "collection_complete": True,
        "field_support": {"checks": [1, 2, 3, 4]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert out.rejection_reason is None
    assert "11" in out.answer and "13.5" in out.answer and "82" in out.answer


@pytest.mark.asyncio
async def test_omitted_fourth_item_still_flagged_uncovered_despite_collection_complete(monkeypatch):
    source = (
        "Substation Vault Safety Protocols\n"
        "(1) Exhaust blowers must sustain 14 air changes per hour.\n"
        "(2) Emergency showers must sit within 9 meters of each panel.\n"
        "(3) Dielectric mats rated to 1,500 V must cover the walkway.\n"
        "(4) Open arcing work without isolation lockouts is forbidden."
    )
    p = _collection_plan(
        source,
        "ข้อกำหนดความปลอดภัยห้องหม้อแปลงมีครบทั้ง 4 ข้อใดบ้าง?",
        "safety_protocols",
        "All four safety protocols",
        resp_lang="th",
    )
    draft_only_three = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "พัดลมดูดอากาศต้องหมุนเวียน 14 รอบต่อชั่วโมง", "spans": ["s1.b1"], "entities": []},
            {"text": "ฝักบัวฉุกเฉินต้องติดตั้งในระยะ 9 เมตรจากแผงไฟ", "spans": ["s1.b1"], "entities": []},
            {"text": "แผ่นยางฉนวนต้องทนแรงดัน 1,500 โวลต์ตามทางเดิน", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [[], [], []],
        "collection_complete": True,
        "field_support": {"safety_protocols": [1, 2, 3]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_only_three)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_only_three)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome != AnswerOutcome.ANSWERED


@pytest.mark.asyncio
async def test_missing_numeric_anchor_still_flagged_uncovered(monkeypatch):
    source = (
        "Substation Vault Safety Protocols\n"
        "(1) Exhaust blowers must sustain 14 air changes per hour.\n"
        "(2) Emergency showers must sit within 9 meters of each panel.\n"
        "(3) Dielectric mats rated to 1,500 V must cover the walkway.\n"
        "(4) Open arcing work without isolation lockouts is forbidden."
    )
    p = _collection_plan(
        source,
        "ข้อกำหนดความปลอดภัยห้องหม้อแปลงมีครบทั้ง 4 ข้อใดบ้าง?",
        "safety_protocols",
        "All four safety protocols",
        resp_lang="th",
    )
    draft_missing_number = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "พัดลมดูดอากาศต้องหมุนเวียน 14 รอบต่อชั่วโมง", "spans": ["s1.b1"], "entities": []},
            {"text": "ฝักบัวฉุกเฉินต้องติดตั้งในระยะ 9 เมตรจากแผงไฟ", "spans": ["s1.b1"], "entities": []},
            {"text": "แผ่นยางฉนวนต้องปูตลอดแนวทางเดิน", "spans": ["s1.b1"], "entities": []},
            {"text": "ห้ามทำงานที่เกิดประกายไฟโดยไม่มีตัวล็อกตัดวงจร", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [[], [], [], []],
        "collection_complete": True,
        "field_support": {"safety_protocols": [1, 2, 3, 4]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_missing_number)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_missing_number)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome != AnswerOutcome.ANSWERED


@pytest.mark.asyncio
async def test_same_language_omitted_ordinal_still_rejected_despite_collection_complete(monkeypatch):
    source = (
        "Pump Station Operating Checks\n"
        "(1) Verify suction pressure holds at 4 bar.\n"
        "(2) Verify seal flush flow holds at 12 L/min.\n"
        "(3) Verify bearing heat stays below 65 °C."
    )
    p = _collection_plan(
        source,
        "List all three pump station operating checks.",
        "operating_checks",
        "All three operating checks",
        resp_lang="en",
    )
    # Same-language claims omitting item (3) & without verbatim/ordinal proof for (2)/(3).
    draft_same_lang = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Verify suction pressure holds at 4 bar.", "spans": ["s1.b1"], "entities": []},
            {"text": "Seal flush flow holds steady.", "spans": ["s1.b1"], "entities": []},
            {"text": "Temperature stays within safe bounds.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [[], [], []],
        "collection_complete": True,
        "field_support": {"operating_checks": [1, 2, 3]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_same_lang)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_same_lang)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome != AnswerOutcome.ANSWERED


@pytest.mark.asyncio
async def test_duplicate_translation_omitting_non_numeric_item_rejected_despite_collection_complete(monkeypatch):
    source = (
        "Laboratory Vault Closeout Checklist\n"
        "(1) Unlock the cabinet.\n"
        "(2) Sign the register."
    )
    p = _collection_plan(
        source,
        "ขั้นตอนปิดห้องแล็บมีครบทั้ง 2 ข้ออะไรบ้าง?",
        "closeout_steps",
        "All closeout checklist steps",
        resp_lang="th",
    )
    # Translates "unlock the cabinet" twice in slightly different words while
    # omitting "sign the register".
    draft_dup = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ปลดล็อกตู้เก็บเอกสาร", "spans": ["s1.b1"], "entities": []},
            {"text": "เปิดล็อกตู้เก็บของ", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"closeout_steps": [1, 2]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_dup)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_dup)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome != AnswerOutcome.ANSWERED
    assert out.outcome in {AnswerOutcome.PARTIAL, AnswerOutcome.INSUFFICIENT_EVIDENCE}


@pytest.mark.asyncio
async def test_mixed_list_with_two_unanchored_items_and_duplicate_rejected(monkeypatch):
    source = (
        "Shift Handover Rules\n"
        "(1) Set exhaust fan to 14 air changes per hour.\n"
        "(2) Unlock the cabinet.\n"
        "(3) Sign the register."
    )
    p = _collection_plan(
        source,
        "ข้อกำหนดการส่งมอบกะมีครบทั้ง 3 ข้ออะไรบ้าง?",
        "handover_rules",
        "All handover rules",
        resp_lang="th",
    )
    draft_mixed_dup = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ตั้งพัดลมระบายอากาศเป็น 14 รอบต่อชั่วโมง", "spans": ["s1.b1"], "entities": []},
            {"text": "ปลดล็อกตู้เก็บเอกสาร", "spans": ["s1.b1"], "entities": []},
            {"text": "เปิดล็อกตู้เก็บของ", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [[], [], []],
        "collection_complete": True,
        "field_support": {"handover_rules": [1, 2, 3]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_mixed_dup)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(draft_mixed_dup)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome != AnswerOutcome.ANSWERED
    assert out.outcome in {AnswerOutcome.PARTIAL, AnswerOutcome.INSUFFICIENT_EVIDENCE}
