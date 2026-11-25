"""Synthetic E2E tests for cross-lingual enumerated list coverage with reviewer item mapping.

Failure class: CROSS_LINGUAL_ENUMERATED_LIST_OVER_AND_UNDER_COVERAGE
When a collection query translates all items of a coarse enumerated span across
languages, `review_lean_claims` attaches `enumerated_items` with stable
`<span_id>.i<ordinal>` IDs and requires `enumerated_item_support` in its schema.
Post-review verification accepts the list only when every item maps cleanly to
a distinct non-duplicate claim covering that item's anchors and meaning.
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
async def test_en_list_translated_cleanly_to_thai_passes_with_wire_item_support(monkeypatch):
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
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
            "s1.b1.i4": [4],
        },
        "auxiliary_claims": [],
    }
    captured = _mock_generation_transport(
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

    review_req = captured[-1]
    assert "enumerated_item_support" in review_req["format"]["properties"]
    assert set(review_req["format"]["properties"]["enumerated_item_support"]["required"]) == {
        "s1.b1.i1", "s1.b1.i2", "s1.b1.i3", "s1.b1.i4",
    }
    user_payload = json.loads(review_req["messages"][-1]["content"])
    assert [it["item_id"] for it in user_payload["enumerated_items"]] == [
        "s1.b1.i1", "s1.b1.i2", "s1.b1.i3", "s1.b1.i4",
    ]


@pytest.mark.asyncio
async def test_three_item_zero_number_translation_passes_with_distinct_item_support(monkeypatch):
    source = (
        "Laboratory Vault Closeout Checklist\n"
        "(1) Unlock the cabinet.\n"
        "(2) Inspect the seal.\n"
        "(3) Sign the register."
    )
    p = _collection_plan(
        source,
        "ขั้นตอนปิดห้องแล็บมีครบทั้ง 3 ข้ออะไรบ้าง?",
        "closeout_steps",
        "All three closeout steps",
        resp_lang="th",
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ปลดล็อกตู้เก็บอุปกรณ์", "spans": ["s1.b1"], "entities": []},
            {"text": "ตรวจสอบสภาพซีลปิดผนึก", "spans": ["s1.b1"], "entities": []},
            {"text": "ลงนามในสมุดทะเบียนควบคุม", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [[], [], []],
        "collection_complete": True,
        "field_support": {"closeout_steps": [1, 2, 3]},
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
        },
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
    assert "ลงนามในสมุดทะเบียนควบคุม" in out.answer


@pytest.mark.asyncio
async def test_th_list_translated_cleanly_to_english_passes_with_item_support(monkeypatch):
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
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
            "s1.b1.i4": [4],
        },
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
    assert "11" in out.answer and "13.5" in out.answer and "82" in out.answer


@pytest.mark.asyncio
async def test_duplicate_same_number_paraphrase_missing_second_item_rejected(monkeypatch):
    source = (
        "Dispatch Line Closing Steps\n"
        "(1) Print 12 labels.\n"
        "(2) Pack 12 cards."
    )
    p = _collection_plan(
        source,
        "ขั้นตอนปิดงานจัดส่งมีครบทั้ง 2 ข้ออะไรบ้าง?",
        "dispatch_steps",
        "All dispatch steps",
        resp_lang="th",
    )
    # Paraphrases "Print 12 labels" twice (both have number 12!) while omitting "Pack 12 cards".
    draft_dup = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "พิมพ์ฉลากจำนวน 12 แผ่น", "spans": ["s1.b1"], "entities": []},
            {"text": "จัดพิมพ์สติกเกอร์ป้ายชื่อให้ครบ 12 ดวง", "spans": ["s1.b1"], "entities": []},
        ],
    }
    # Even if reviewer mistakenly checks collection_complete=True, item i2 has [].
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"dispatch_steps": [1, 2]},
        "enumerated_item_support": {
            "s1.b1.i1": [1, 2],
            "s1.b1.i2": [],
        },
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
async def test_omitted_fourth_item_still_flagged_uncovered(monkeypatch):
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
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
            "s1.b1.i4": [],
        },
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
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
            "s1.b1.i4": [4],
        },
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
async def test_numbered_paraphrases_cannot_bypass_authoritative_empty_item_support(monkeypatch):
    source = (
        "Dispatch Line Closing Steps\n"
        "(1) Print 12 labels.\n"
        "(2) Pack 12 cards."
    )
    base = _collection_plan(
        source,
        "ขั้นตอนปิดงานจัดส่งมีครบทั้ง 2 ข้ออะไรบ้าง?",
        "dispatch_steps",
        "All dispatch steps",
        resp_lang="th",
    )
    p = replace(
        base,
        plan=replace(
            base.plan,
            answer_spec=replace(base.plan.answer_spec, allow_partial=False),
        ),
    )
    draft_numbered_dup = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "(1) พิมพ์ฉลากจำนวน 12 แผ่น", "spans": ["s1.b1"], "entities": []},
            {"text": "(2) จัดพิมพ์สติกเกอร์ป้ายชื่อให้ครบ 12 ดวง", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"dispatch_steps": [1, 2]},
        "enumerated_item_support": {
            "s1.b1.i1": [1, 2],
            "s1.b1.i2": [],
        },
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_numbered_dup)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_required_scope_incomplete"
    assert trace["lean_scope_completeness"]["uncovered_enumerated_items"] is True
    assert trace["lean_scope_completeness"]["collection_covered"] is False


@pytest.mark.asyncio
async def test_compacting_pruned_auxiliary_claim_preserves_enumerated_item_support(monkeypatch):
    source = (
        "Laboratory Vault Closeout Checklist\n"
        "(1) Unlock the cabinet.\n"
        "(2) Inspect the seal.\n"
        "(3) Sign the register."
    )
    p = _collection_plan(
        source,
        "ขั้นตอนปิดห้องแล็บมีครบทั้ง 3 ข้ออะไรบ้าง?",
        "closeout_steps",
        "All three closeout steps",
        resp_lang="th",
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ปลดล็อกตู้เก็บอุปกรณ์", "spans": ["s1.b1"], "entities": []},
            {"text": "ตรวจสอบสภาพซีลปิดผนึก", "spans": ["s1.b1"], "entities": []},
            {"text": "ลงนามในสมุดทะเบียนควบคุม", "spans": ["s1.b1"], "entities": []},
            {"text": "ส่วนนี้เป็นขั้นตอนปิดห้องแล็บ", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True, True],
        "entity_mentions": [[], [], [], []],
        "collection_complete": True,
        "field_support": {"closeout_steps": [1, 2, 3]},
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
            "s1.b1.i3": [3],
        },
        "auxiliary_claims": [4],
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
    assert "ลงนามในสมุดทะเบียนควบคุม" in out.answer


@pytest.mark.asyncio
async def test_legitimately_similar_translated_items_inlet_vs_outlet_pass(monkeypatch):
    source = (
        "Cooling Manifold Valve Checks\n"
        "(1) Open the inlet isolation valve slowly before pump start.\n"
        "(2) Open the outlet isolation valve slowly before pump start."
    )
    p = _collection_plan(
        source,
        "ขั้นตอนตรวจสอบวาล์วท่อหล่อเย็นมีครบทั้ง 2 ข้ออะไรบ้าง?",
        "valve_checks",
        "All valve checks",
        resp_lang="th",
    )
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "เปิดวาล์วแยกฝั่งขาเข้าอย่างช้าๆ ก่อนเดินเครื่องปั๊ม", "spans": ["s1.b1"], "entities": []},
            {"text": "เปิดวาล์วแยกฝั่งขาออกอย่างช้าๆ ก่อนเดินเครื่องปั๊ม", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"valve_checks": [1, 2]},
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
        },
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
    assert "ขาเข้า" in out.answer and "ขาออก" in out.answer


@pytest.mark.asyncio
async def test_numbered_wrong_quantity_cannot_bypass_nonempty_item_support(monkeypatch):
    source = (
        "Dispatch Line Closing Steps\n"
        "(1) Print 12 labels.\n"
        "(2) Pack 8 cards."
    )
    base = _collection_plan(
        source,
        "ขั้นตอนปิดงานจัดส่งมีครบทั้ง 2 ข้ออะไรบ้าง?",
        "dispatch_steps",
        "All dispatch steps",
        resp_lang="th",
    )
    p = replace(
        base,
        plan=replace(
            base.plan,
            answer_spec=replace(base.plan.answer_spec, allow_partial=False),
        ),
    )
    draft_wrong_qty = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "(1) พิมพ์ฉลากจำนวน 12 แผ่น", "spans": ["s1.b1"], "entities": []},
            {"text": "(2) บรรจุการ์ดจำนวน 12 ใบ", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [[], []],
        "collection_complete": True,
        "field_support": {"dispatch_steps": [1, 2]},
        "enumerated_item_support": {
            "s1.b1.i1": [1],
            "s1.b1.i2": [2],
        },
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_wrong_qty)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.INSUFFICIENT_EVIDENCE
    assert out.rejection_reason == "lean_required_scope_incomplete"
    assert trace["lean_scope_completeness"]["uncovered_enumerated_items"] is True
    assert trace["lean_scope_completeness"]["collection_covered"] is False
