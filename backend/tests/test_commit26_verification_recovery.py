"""Synthetic bilingual (EN/TH) verification recovery tests for Commit 26.

Failure classes covered (no evaluation data):
1. INTRA_PARENT_HEADER_AND_ADJACENT_SPAN_OMISSION (header entity/id, lead-in, continuation, pos+/-1 prose shift; negative controls on table rows, section boundaries, and negative polarity).
2. VERIFIED_DOCUMENT_TITLE_IDENTITY_OMISSION (verified active title identity vs differing upload filename).
3. DOMAIN_QUOTATION_FALSE_TRIGGER (price quotation / vendor quote vs explicit verbatim quote).
4. DEGRADED_RETRY_OVERWRITE (restore original draft when retry produces strictly fewer passing claims).
5. SPURIOUS_ENTITY_REPAIR_TRIGGER_AND_TRUNCATION (ignore entity type label without extra LLM call; preserve fail-closed off_claim_entity).
"""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from app.services.title_identity import SourceTitleIdentity, TITLE_IDENTITY_VERSION
from app.utils.document_structure import build_locator_plan
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


def _unit_draft(text: str, spans: list[str], entities: list[str] | None = None, *, status: str = "answered") -> str:
    return json.dumps({
        "status": status,
        "missing_fields": [],
        "claims": [{"text": text, "spans": spans, "entities": entities or []}],
    }, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,header,body,claim,entity,has_locator",
    [
        (
            "What inspection interval does Cedar Solar Co. follow?",
            "Cedar Solar Co. Operations Guide",
            "Routine panel inspection is required every 14 days.",
            "Cedar Solar Co. requires routine panel inspection every 14 days.",
            "Cedar Solar Co.",
            False,
        ),
        (
            "ตามข้อ 3 ของบริษัทใบชา จำกัด ต้องตรวจสอบระบบใดบ้าง",
            "ระเบียบปฏิบัติ บริษัทใบชา จำกัด",
            "ข้อ 3 ให้ตรวจสอบวาล์วน้ำหลักทุก 7 วัน",
            "ตามข้อ 3 บริษัทใบชา จำกัด ให้ตรวจสอบวาล์วน้ำหลักทุก 7 วัน",
            "บริษัทใบชา จำกัด",
            True,
        ),
    ],
)
async def test_parent_header_entity_inheritance_works_with_and_without_locator(
    monkeypatch, query, header, body, claim, entity, has_locator,
):
    chunk = f"{header}\n\nIntroductory note.\n\n{body}"
    p = planned(chunk, query=query)
    if has_locator:
        p = replace(p, locator_plan=build_locator_plan(query))
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [[entity]],
        }, ensure_ascii=False)}, "done_reason": "stop"},
    ])
    trace: dict = {}
    result = await lean.finalize_lean_response(_unit_draft(claim, ["s1.b3"], [entity]), p, trace=trace)
    assert len(calls) == 1
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None
    assert any(link["span_id"] == "s1.b1" for link in trace.get("lean_sibling_heading_links", []))


@pytest.mark.asyncio
async def test_table_row_swap_entity_borrowing_remains_rejected(monkeypatch):
    table_chunk = (
        "| Facility | Pressure |\n|---|---|\n"
        "[Table row 1] Cedar Depot | 12 bar\n\n"
        "[Table row 2] Harbor Depot | 18 bar"
    )
    claim = "Cedar Depot operates at 18 bar."
    p = planned(table_chunk, query="What operating pressures are recorded?")
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [["Cedar Depot"]],
        })}, "done_reason": "stop"},
    ])
    result = await lean.finalize_lean_response(_unit_draft(claim, ["s1.b2"], ["Cedar Depot"]), p)
    assert len(calls) == 1
    assert result.answer is None
    assert result.rejection_reason == "lean_claim_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk,cited_span,expected_linked_span,claim",
    [
        (
            "Operating Checklist:\n\nMaintain flow rate at 45 litres per minute.",
            "s1.b2",
            "s1.b1",
            "Operating Checklist requires maintaining flow rate at 45 litres per minute.",
        ),
        (
            "ข้อกำหนดการระบายน้ำมีดังนี้:\n\nเปิดวาล์วระบายน้ำหลักเป็นเวลา 15 นาทีทุกเช้า",
            "s1.b2",
            "s1.b1",
            "ข้อกำหนดการระบายน้ำกำหนดให้เปิดวาล์วระบายน้ำหลัก 15 นาทีทุกเช้า",
        ),
        (
            "Safety inspection procedures:\n\nVerify gauge calibration reading at 120 kPa.",
            "s1.b1",
            "s1.b2",
            "Safety inspection procedures verify gauge calibration reading at 120 kPa.",
        ),
    ],
)
async def test_adjacent_lead_in_and_continuation_auto_linking(
    monkeypatch, chunk, cited_span, expected_linked_span, claim,
):
    p = planned(chunk, query="What procedure applies?")
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [[]],
        })}, "done_reason": "stop"},
    ])
    trace: dict = {}
    result = await lean.finalize_lean_response(_unit_draft(claim, [cited_span]), p, trace=trace)
    assert len(calls) == 1
    assert result.answer is not None
    assert any(link["span_id"] == expected_linked_span for link in trace.get("lean_sibling_heading_links", []))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk,cited_span,expected_linked_span,claim",
    [
        (
            "Workers clean benches before opening.\n\nGreenhouse vents hold 32 Celsius maximum.",
            "s1.b1",
            "s1.b2",
            "Greenhouse vents hold 32 Celsius maximum.",
        ),
        (
            "เจ้าหน้าที่ทำความสะอาดพื้นที่ก่อนเปิดทำการ\n\nถังน้ำสำรองมีความจุสูงสุด 500 ลิตร",
            "s1.b1",
            "s1.b2",
            "ถังน้ำสำรองมีความจุสูงสุด 500 ลิตร",
        ),
    ],
)
async def test_off_by_one_prose_span_shift_recovery(
    monkeypatch, chunk, cited_span, expected_linked_span, claim,
):
    p = planned(chunk, query="What capacity or temperature is specified?")
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [[]],
        })}, "done_reason": "stop"},
    ])
    trace: dict = {}
    result = await lean.finalize_lean_response(_unit_draft(claim, [cited_span]), p, trace=trace)
    assert len(calls) == 1
    assert result.answer is not None
    assert any(link["span_id"] == expected_linked_span for link in trace.get("lean_sibling_heading_links", []))


@pytest.mark.asyncio
async def test_continuation_does_not_cross_section_boundary_or_borrow_negative_polarity(monkeypatch):
    # Cross-section negative clause cannot be borrowed from pos+1 Section 2.
    chunk = "Section 1 Staff open the east gate at 06:00.\n\nSection 2 Heavy vehicles must not enter the east gate."
    claim = "Heavy vehicles must not enter the east gate."
    p = planned(chunk, query="What does Section 1 say about the east gate?")
    calls = _mock_generation_transport(monkeypatch, [])
    result = await lean.finalize_lean_response(_unit_draft(claim, ["s1.b1"]), p)
    assert calls == []
    assert result.answer is None
    assert result.rejection_reason == "lean_unsupported_negative_assertion"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upload_name,verified_title,body,claim",
    [
        (
            "doc_99.pdf",
            "Cedar Solar Policy",
            "Annual audit takes place in October.",
            "Cedar Solar Policy schedules annual audit in October.",
        ),
        (
            "file_08.pdf",
            "นโยบายพลังงานแสงอาทิตย์ซีดาร์",
            "กำหนดตรวจประเมินระบบทุกเดือนตุลาคม",
            "นโยบายพลังงานแสงอาทิตย์ซีดาร์ กำหนดตรวจประเมินระบบทุกเดือนตุลาคม",
        ),
    ],
)
async def test_verified_active_document_title_identity_accepted(
    monkeypatch, upload_name, verified_title, body, claim,
):
    p = planned(body, query=f"What does {verified_title} schedule?")
    title_ident = SourceTitleIdentity(
        title=verified_title,
        identity_kind="cover_heading",
        page_number=1,
        ingestion_run_id="active",
        extractor_version=TITLE_IDENTITY_VERSION,
    )
    resolved_doc = SimpleNamespace(
        id="d0",
        name=upload_name,
        ready=True,
        status="ready",
        active_ingestion_run_id="active",
        title_identities=(title_ident,),
        active_title_identities=(title_ident,),
    )
    parent = replace(p.rag_result.parent_chunks[0], document_id="d0", document_name=upload_name)
    p = replace(
        p,
        plan=replace(p.plan, resolved_documents=(resolved_doc,)),
        rag_result=replace(p.rag_result, parent_chunks=[parent]),
    )
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [[verified_title]],
        }, ensure_ascii=False)}, "done_reason": "stop"},
    ])
    result = await lean.finalize_lean_response(
        _unit_draft(claim, ["s1.b1"], [verified_title]), p,
    )
    assert len(calls) == 1
    assert result.answer is not None and claim in result.answer
    assert result.rejection_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected_ok",
    [
        ("What is the price quotation validity period?", True),
        ("According to the vendor quote, what is the fee?", True),
        ("Quote the exact sentence verbatim.", False),
        ("คัดข้อความตามต้นฉบับ", False),
    ],
)
async def test_domain_quotation_does_not_false_trigger_strict_verbatim_mode(
    monkeypatch, query, expected_ok,
):
    source = "Submitted offers remain valid for 30 days and carry a 500 THB fee."
    claim = "The validity is 30 days with a 500 THB fee."
    p = planned(source, query=query)
    if expected_ok:
        calls = _mock_generation_transport(monkeypatch, [
            {"message": {"content": json.dumps({
                "supported": [True],
                "absence_claims": [],
                "entity_mentions": [[]],
            })}, "done_reason": "stop"},
        ])
    else:
        calls = _mock_generation_transport(monkeypatch, [])
    result = await lean.finalize_lean_response(_unit_draft(claim, ["s1.b1"]), p)
    if expected_ok:
        assert len(calls) == 1
        assert result.answer is not None and result.rejection_reason is None
    else:
        assert calls == []
        assert result.answer is None
        assert result.rejection_reason == "lean_nonverbatim_quotation"


@pytest.mark.asyncio
async def test_retry_degradation_guard_restores_original_on_fewer_passing_claims(monkeypatch):
    # 2 facts in source; initial draft has 1 valid + 1 unsupported negative claim triggering negative retry.
    # Retry returns answered with a broken claim (0 passing) instead of keeping valid fact -> restore original.
    source = "Nursery hours are 08:00 to 17:00.\n\nEmergency phone line is extension 204."
    p = planned(source, query="What are nursery hours and emergency phone rules?")
    orig_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Nursery hours are 08:00 to 17:00.", "spans": ["s1.b1"], "entities": []},
            {"text": "Parking fees are not charged on weekends.", "spans": ["s1.b2"], "entities": []},
        ],
    }
    degraded_retry = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Nursery hours are 09:00 to 18:00.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(orig_draft)}, "done_reason": "stop"},
        {"message": {"content": json.dumps(degraded_retry)}, "done_reason": "stop"},
    ])
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert len(calls) == 2
    assert [c["text"] for c in json.loads(raw)["claims"]] == [c["text"] for c in orig_draft["claims"]]
    assert trace["lean_retry"]["recovered"] is False
    assert trace["lean_retry"]["fallback_from_degraded_retry"] is True


@pytest.mark.asyncio
async def test_retry_guard_accepts_retry_when_unsupported_negative_removed_without_losing_positive(monkeypatch):
    source = "Nursery hours are 08:00 to 17:00.\n\nEmergency phone line is extension 204."
    p = planned(source, query="What are nursery hours?")
    orig_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Nursery hours are 08:00 to 17:00.", "spans": ["s1.b1"], "entities": []},
            {"text": "Weekend fees do not apply.", "spans": ["s1.b2"], "entities": []},
        ],
    }
    clean_retry = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Nursery hours are 08:00 to 17:00.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(orig_draft)}, "done_reason": "stop"},
        {"message": {"content": json.dumps(clean_retry)}, "done_reason": "stop"},
    ])
    trace: dict = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert len(calls) == 2
    assert [c["text"] for c in json.loads(raw)["claims"]] == [c["text"] for c in clean_retry["claims"]]
    assert trace["lean_retry"]["recovered"] is True
    assert "fallback_from_degraded_retry" not in trace["lean_retry"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_mention,expect_system_error", [
    ("organization", False),
    ("Atlantis Council", True),
])
async def test_entity_type_label_ignored_without_extra_repair_while_off_claim_fails_closed(
    monkeypatch, bad_mention, expect_system_error,
):
    source = "Cedar Depot opens at 08:00."
    claim = "Cedar Depot opens at 08:00 daily."
    p = planned(source, query="When does Cedar Depot open?")
    replies = [
        {"message": {"content": json.dumps({
            "supported": [True],
            "absence_claims": [],
            "entity_mentions": [["Cedar Depot", bad_mention]],
        })}, "done_reason": "stop"},
    ]
    if expect_system_error:
        replies.append({
            "message": {"content": json.dumps({"entity_mentions": [["Atlantis Council"]]})},
            "done_reason": "stop",
        })
    calls = _mock_generation_transport(monkeypatch, replies)
    trace: dict = {}
    result = await finalize_response_for_path(
        _unit_draft(claim, ["s1.b1"], ["Cedar Depot"]), p, generation_trace=trace,
    )
    if expect_system_error:
        assert len(calls) == 2
        assert result.outcome is AnswerOutcome.SYSTEM_ERROR
        assert trace["lean_entity_mention_repair"]["reason"] == "off_claim_entity"
    else:
        assert len(calls) == 1
        assert result.outcome is AnswerOutcome.ANSWERED
        assert "lean_entity_mention_repair" not in trace
        assert bad_mention in trace["lean_entity_audit"][0]["ignored_mentions"]
