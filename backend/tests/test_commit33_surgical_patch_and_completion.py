"""Synthetic E2E tests for Commit 33: Thai clause coalescing, table-total alignment, surgical patch, & completion pass.

Failure classes covered (no evaluation data):
1. THAI_LINE_WRAP_SPAN_SPLITTING (_plain_blocks merges subordinate wrapped Thai clause without merging headings/list items).
2. INTRA_PARENT_SPAN_OMISSION (table total row auto-links uniquely in finalize_lean_response; non-total rows stay rejected).
3. WHOLE_DRAFT_RETRY_DEGRADATION (Surgical Claim Patch locks passing claims and repairs failing claim into 3/3 ANSWERED).
4. SINGLE_PASS_MULTI_FIELD_OMISSION (Missing-Field Completion Pass upgrades PARTIAL -> ANSWERED when grounded, stays PARTIAL on unanswerable missing field, and never triggers on not_found).
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services.answer_outcome import AnswerOutcome
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import generate_lean_response
from app.services.lean_source_spans import catalog_source_spans
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


def test_thai_wrapped_clause_coalescing_preserves_headings_and_list_items():
    p_doc = (
        "หมวดที่ 1 หลักเกณฑ์ทั่วไป\n\n"
        "ให้ผู้ขออนุญาตยื่นคำขอรับรองระบบผลิตไฟฟ้าพลังงานแสงอาทิตย์ต่อสำนักงานเขตพื้นที่ภายในกำหนดเวลา\n\n"
        "ซึ่งต้องผ่านการตรวจสอบมาตรฐานความปลอดภัยทางไฟฟ้าก่อนการเชื่อมต่อเข้าระบบจำหน่าย\n\n"
        "(1) สำเนาเอกสารแสดงกรรมสิทธิ์สถานที่ติดตั้ง"
    )
    parent = planned(p_doc, query="หลักเกณฑ์คืออะไร").rag_result.parent_chunks[0]
    spans = catalog_source_spans([parent])
    texts = [parent.text[s["start"]:s["end"]] for s in spans]
    assert len(texts) == 3
    assert texts[0] == "หมวดที่ 1 หลักเกณฑ์ทั่วไป"
    assert "ซึ่งต้องผ่านการตรวจสอบมาตรฐานความปลอดภัย" in texts[1]
    assert texts[2].startswith("(1)")


@pytest.mark.asyncio
async def test_same_table_summary_total_row_links_uniquely_in_finalizer(monkeypatch):
    table_source = (
        "[Table row 1] หมวด: ค่าตรวจสภาพ | จำนวน: 1,200 บาท [/Table row 1]\n"
        "[Table row 2] หมวด: ค่าขึ้นทะเบียน | จำนวน: 800 บาท [/Table row 2]\n"
        "[Table row 3] ยอดรวมทั้งหมด: 2,000 บาท [/Table row 3]"
    )
    p = planned(table_source, query="ยอดรวมค่าใช้จ่ายทั้งหมดเท่าใด")
    # Model cites row 1 instead of row 3 for the 2,000 total; finalizer aligns row 3 uniquely.
    draft_total = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ยอดรวมค่าใช้จ่ายทั้งหมดคือ 2,000 บาท", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [[]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"}],
    )
    trace: dict = {}
    outcome = await finalize_response_for_path(
        json.dumps(draft_total, ensure_ascii=False), p, generation_trace=trace,
    )
    assert outcome.outcome == AnswerOutcome.ANSWERED
    assert "2,000" in outcome.answer


@pytest.mark.asyncio
async def test_same_table_summary_total_negative_control_rejects_unbacked_number(monkeypatch):
    table_source = (
        "[Table row 1] หมวด: ค่าตรวจสภาพ | จำนวน: 1,200 บาท [/Table row 1]\n"
        "[Table row 2] หมวด: ค่าขึ้นทะเบียน | จำนวน: 800 บาท [/Table row 2]\n"
        "[Table row 3] ยอดรวมทั้งหมด: 2,000 บาท [/Table row 3]"
    )
    p = planned(table_source, query="ยอดรวมค่าใช้จ่ายทั้งหมดเท่าใด")
    bad_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ยอดรวมค่าใช้จ่ายทั้งหมดคือ 9,999 บาท", "spans": ["s1.b1"], "entities": []},
        ],
    }
    _mock_generation_transport(monkeypatch, [])
    bad_out = await finalize_response_for_path(
        json.dumps(bad_draft, ensure_ascii=False), p, generation_trace={},
    )
    assert not bad_out.outcome.answered
    assert bad_out.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
async def test_surgical_claim_patch_preserves_locked_claims_and_repairs_failing_claim(monkeypatch):
    source = (
        "Solar Pump X1 flow rate is 40 L/min.\n\n"
        "Operating potential: 24 VDC.\n\n"
        "Solar Pump X1 warranty period is 5 years."
    )
    query = "What are the flow rate, voltage, and warranty of Solar Pump X1?"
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
    # Claims 1 & 3 pass; Claim 2 wrongly cites s1.b1 instead of s1.b2 with zero term overlap with s1.b2.
    draft1 = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
            {"text": "Voltage rating is 24 VDC.", "spans": ["s1.b1"], "entities": []},
            {"text": "Solar Pump X1 has a warranty period of 5 years.", "spans": ["s1.b3"], "entities": ["Solar Pump X1"]},
        ],
    }
    patch_resp = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Operating potential is 24 VDC.", "spans": ["s1.b2"], "entities": []},
        ],
    }
    review = {
        "absence_claims": [],
        "supported": [True, True, True],
        "entity_mentions": [["Solar Pump X1"], ["Solar Pump X1"], []],
        "field_support": {"flow_rate": [1], "warranty": [2], "voltage": [3]},
        "auxiliary_claims": [],
    }
    requests = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft1)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(patch_resp)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace["lean_retry"]["mode"] == "surgical_patch"
    assert trace["lean_retry"]["locked_passing_count"] == 2
    assert trace["lean_retry"]["repaired_added_count"] == 1
    assert len(requests) == 2

    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert len(requests) == 3
    assert outcome.outcome == AnswerOutcome.ANSWERED
    assert "40 L/min" in outcome.answer
    assert "24 VDC" in outcome.answer
    assert "5 years" in outcome.answer


def _multi_field_pump_plan():
    source = (
        "Solar Pump X1 flow rate is 40 L/min.\n\n"
        "Solar Pump X1 warranty period is 5 years."
    )
    query = "What are the flow rate and warranty period of Solar Pump X1?"
    p = planned(source, query=query)
    return replace(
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
                    RequestedField("warranty", "Warranty period", True),
                ),
            ),
        ),
    )


@pytest.mark.asyncio
async def test_missing_field_completion_upgrades_partial_to_answered(monkeypatch):
    p = _multi_field_pump_plan()
    draft1 = {
        "status": "partial",
        "missing_fields": ["warranty"],
        "claims": [
            {"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
        ],
    }
    comp_found = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Solar Pump X1 has a warranty period of 5 years.", "spans": ["s1.b2"], "entities": ["Solar Pump X1"]},
        ],
    }
    review_full = {
        "absence_claims": [],
        "supported": [True, True],
        "entity_mentions": [["Solar Pump X1"], ["Solar Pump X1"]],
        "field_support": {"flow_rate": [1], "warranty": [2]},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft1)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(comp_found)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_full)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace["lean_completion_pass"]["attempted"] is True
    assert trace["lean_completion_pass"]["added_claims"] == 1
    assert trace["lean_completion_pass"]["remaining_missing_fields"] == []
    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.ANSWERED
    assert "40 L/min" in outcome.answer and "5 years" in outcome.answer


@pytest.mark.asyncio
async def test_missing_field_completion_stays_partial_when_absent_and_never_runs_on_not_found(monkeypatch):
    p = _multi_field_pump_plan()
    draft1 = {
        "status": "partial",
        "missing_fields": ["warranty"],
        "claims": [
            {"text": "Solar Pump X1 has a flow rate of 40 L/min.", "spans": ["s1.b1"], "entities": ["Solar Pump X1"]},
        ],
    }
    comp_absent = {"status": "not_found", "missing_fields": ["warranty"], "claims": []}
    review_partial = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["Solar Pump X1"]],
        "field_support": {"flow_rate": [1], "warranty": []},
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft1)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(comp_absent)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_partial)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert trace["lean_completion_pass"]["added_claims"] == 0
    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.PARTIAL
    assert any(n.code == "partial_answer_limitation" and "Warranty" in n.message for n in outcome.system_notices)


@pytest.mark.asyncio
async def test_completion_pass_never_runs_when_initial_draft_not_found(monkeypatch):
    p = _multi_field_pump_plan()
    not_found_draft = {"status": "not_found", "missing_fields": [], "claims": []}
    reqs = _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(not_found_draft)}, "done": True, "done_reason": "stop"}],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    assert len(reqs) == 1
    assert "lean_completion_pass" not in trace
    outcome = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert outcome.outcome == AnswerOutcome.REFUSED
