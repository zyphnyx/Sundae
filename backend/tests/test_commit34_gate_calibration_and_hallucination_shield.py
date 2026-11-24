"""Synthetic E2E tests for Commit 34: deterministic gate calibration & en_query_on_th_doc hallucination shield.

Failure classes covered (no evaluation data):
1. PDF_SUPERSCRIPT_IDENTIFIER_OVER_REJECTION (flattened PDF superscripts R^2/R2, m^2/m2 pass while m^3 vs m2 fails).
2. NUMERAL_SCRIPT_AND_COUNT_OVER_REJECTION (Thai-digit enumerated list count passes when exact, rejects wrong count).
3. CROSS_LINGUAL_NEGATIVE_AND_ENTITY_OVER_REJECTION (cross-lingual เว้นแต่/exempt exclusion delegates to review while positive span fails pre-review; generic calendar/month mentions pass).
4. CROSS_SUBSECTION_STANDARD_ID_AND_OCR_ORG_HALLUCINATION (fabricated 'Ministry of Finance' against OCR noise without 'กระทรวง' is rejected by lean_entity_audit, while grounded 'กระทรวงการคลัง' passes; prompt wire asserts anti-conflation & anti-OCR-fabrication rules).
"""
from __future__ import annotations

import json

import pytest

from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from app.services.lean_answer import generate_lean_response
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
async def test_pdf_flattened_superscripts_match_exact_exponent_and_reject_wrong_exponent(monkeypatch):
    source = "Surface irradiance area is 25 m2 and coefficient of determination R² equals 0.94."
    p = planned(source, query="What are the area unit and R squared value?")
    good_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "The surface irradiance area is 25 m² and R^2 is 0.94.", "spans": ["s1.b1"], "entities": []},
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
        [
            {"message": {"content": json.dumps(good_draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace: dict = {}
    raw = await generate_lean_response(p, trace=trace)
    out = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert out.outcome == AnswerOutcome.ANSWERED
    assert "0.94" in out.answer

    # Wrong exponent m³ against m2 must still be rejected deterministically!
    bad_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "The surface irradiance volume is 25 m³.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    bad_out = await finalize_response_for_path(json.dumps(bad_draft), p, generation_trace={})
    assert not bad_out.outcome.answered
    assert bad_out.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
async def test_thai_digit_enumerated_list_count_matches_exact_and_rejects_wrong_count(monkeypatch):
    source = (
        "ผู้ขออนุญาตต้องยื่นเอกสารประกอบดังนี้:\n"
        "(๑) สำเนาทะเบียนบ้าน\n"
        "(๒) แผนผังบริเวณติดตั้ง\n"
        "(๓) หนังสือรับรองความปลอดภัยวิศวกร"
    )
    p = planned(source, query="ต้องยื่นเอกสารกี่ข้อและมีอะไรบ้าง")
    good_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {
                "text": "ผู้ขออนุญาตต้องยื่นเอกสารจำนวน 3 ข้อ ได้แก่ (๑) สำเนาทะเบียนบ้าน (๒) แผนผังบริเวณติดตั้ง และ (๓) หนังสือรับรองความปลอดภัยวิศวกร",
                "spans": ["s1.b1"],
                "entities": [],
            },
        ],
    }
    review = {"absence_claims": [], "supported": [True], "entity_mentions": [[]], "auxiliary_claims": []}
    _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"}],
    )
    out = await finalize_response_for_path(json.dumps(good_draft, ensure_ascii=False), p, generation_trace={})
    assert out.outcome == AnswerOutcome.ANSWERED

    wrong_draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "ผู้ขออนุญาตต้องยื่นเอกสารจำนวน 4 ข้อ", "spans": ["s1.b1"], "entities": []},
        ],
    }
    bad_out = await finalize_response_for_path(json.dumps(wrong_draft, ensure_ascii=False), p, generation_trace={})
    assert not bad_out.outcome.answered
    assert bad_out.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
async def test_cross_lingual_exclusion_negative_delegates_to_review_and_positive_span_stays_blocked(monkeypatch):
    thai_excl_source = "มาตรการนี้ใช้บังคับแก่โรงงานทุกประเภท เว้นแต่โรงงานขนาดเล็กที่ไม่ต้องยื่นรายงานประจำเดือน"
    p_excl = planned(thai_excl_source, query="Does the monthly reporting rule apply to small factories?")
    claim_excl = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Small factories are not required to submit monthly reports under this exclusion.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review = {"absence_claims": [], "supported": [True], "entity_mentions": [[]], "auxiliary_claims": []}
    _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"}],
    )
    out = await finalize_response_for_path(json.dumps(claim_excl), p_excl, generation_trace={})
    assert out.outcome == AnswerOutcome.ANSWERED

    thai_pos_source = "โรงงานขนาดเล็กมีกำหนดยื่นรายงานประจำเดือนทุกสิ้นเดือน"
    p_pos = planned(thai_pos_source, query="When do small factories report?")
    bad_out = await finalize_response_for_path(json.dumps(claim_excl), p_pos, generation_trace={})
    assert not bad_out.outcome.answered
    assert bad_out.rejection_reason == "lean_unsupported_negative_assertion"


@pytest.mark.asyncio
async def test_cross_lingual_fabricated_ministry_is_rejected_against_ocr_noise(monkeypatch):
    # Adversarial: Thai source has garbled OCR tokens and NO กระทรวง, yet EN claim leaks "Ministry of Finance".
    noisy_source = "กำหนดยื่นแบบภายในเดือนมีนาคม สำหรับผู้ประกอบการในเขตพื้นที่ทดลอง xqz กทท มทภ"
    p_bad = planned(noisy_source, query="Which institution and month apply to the trial zone?")
    draft_bad = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Operators in the trial zone must file in March with the Ministry of Finance.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review_bad = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["March", "Ministry of Finance"]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [{"message": {"content": json.dumps(review_bad)}, "done": True, "done_reason": "stop"}],
    )
    trace_bad: dict = {}
    out_bad = await finalize_response_for_path(json.dumps(draft_bad), p_bad, generation_trace=trace_bad)
    assert not out_bad.outcome.answered
    assert out_bad.rejection_reason == "lean_claim_unsupported"
    assert "Ministry of Finance" in trace_bad["lean_entity_audit"][0]["unsupported"]


@pytest.mark.asyncio
async def test_cross_lingual_grounded_ministry_and_month_pass(monkeypatch):
    grounded_source = "กำหนดยื่นแบบภายในเดือนมีนาคมต่อกระทรวงการคลังสำหรับผู้ประกอบการในเขตพื้นที่ทดลอง"
    p_ok = planned(grounded_source, query="Which institution and month apply to the trial zone?")
    draft_ok = {
        "status": "answered",
        "missing_fields": [],
        "claims": [
            {"text": "Operators in the trial zone must file in March with the Ministry of Finance.", "spans": ["s1.b1"], "entities": []},
        ],
    }
    review_ok = {
        "absence_claims": [],
        "supported": [True],
        "entity_mentions": [["March", "Ministry of Finance"]],
        "auxiliary_claims": [],
    }
    _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft_ok)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review_ok)}, "done": True, "done_reason": "stop"},
        ],
    )
    trace_ok: dict = {}
    raw_ok = await generate_lean_response(p_ok, trace=trace_ok)
    out_ok = await finalize_response_for_path(raw_ok, p_ok, generation_trace=trace_ok)
    assert out_ok.outcome == AnswerOutcome.ANSWERED
    assert "Ministry of Finance" in out_ok.answer


@pytest.mark.asyncio
async def test_prompt_wire_includes_cross_subsection_standard_id_and_ocr_org_shield(monkeypatch):
    source = "Section 1 defines Standard ISO 9001."
    p = planned(source, query="What standard does Section 1 define?")
    draft = {
        "status": "answered",
        "missing_fields": [],
        "claims": [{"text": "Section 1 defines Standard ISO 9001.", "spans": ["s1.b1"], "entities": ["ISO 9001"]}],
    }
    review = {"absence_claims": [], "supported": [True], "entity_mentions": [["ISO 9001"]], "auxiliary_claims": []}
    reqs = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": json.dumps(draft)}, "done": True, "done_reason": "stop"},
            {"message": {"content": json.dumps(review)}, "done": True, "done_reason": "stop"},
        ],
    )
    raw = await generate_lean_response(p, trace={})
    out = await finalize_response_for_path(raw, p, generation_trace={})
    assert out.outcome == AnswerOutcome.ANSWERED
    gen_sys = reqs[0]["messages"][0]["content"]
    rev_sys = reqs[1]["messages"][0]["content"]
    assert "standard code" in gen_sys and "garbled OCR tokens" in gen_sys
    assert "standard/code identifier" in rev_sys and "ministry/agency/organization" in rev_sys
