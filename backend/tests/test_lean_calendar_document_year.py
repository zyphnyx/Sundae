"""Synthetic unit tests for calendar year qualification from document context."""
from decimal import Decimal
import pytest

from app.services.vector_search import RetrievedParentChunk
from app.services.lean_verification import (
    LeanClaim,
    LeanQuote,
    LeanDraft,
    _check_claim,
    numbers,
    thai_word_numbers,
    english_word_numbers,
)


def _make_parents(*specs):
    parents = []
    for i, spec in enumerate(specs, 1):
        parents.append(
            RetrievedParentChunk(
                id=f"parent-{i}",
                chunk_index=spec.get("chunk_index", i),
                document_id=spec.get("document_id", "doc-1"),
                document_name=spec.get("document_name", "doc.pdf"),
                text=spec["text"],
            )
        )
    return parents


def test_calendar_year_qualifier_from_document_name():
    parents = _make_parents({
        "document_name": "financial_statement_2566.pdf",
        "text": "รายได้รวมของบริษัทมีมูลค่า 500 ล้านบาท",
    })
    query = "ตามรายงานปี 2566 รายได้เป็นเท่าไร?"
    q_nums = numbers(query) | thai_word_numbers(query) | english_word_numbers(query)
    claim = LeanClaim(
        text="รายได้ประจำปี 2566 เท่ากับ 500 ล้านบาท",
        evidence=[1],
    )
    draft = LeanDraft(
        claims=[claim],
        evidence=[LeanQuote(source=1, quote="มีมูลค่า 500 ล้านบาท")],
        status="answered",
        missing_fields=[],
    )
    draft.evidence[0]._unit_citation = True
    checked, reason = _check_claim(claim, draft, {1}, parents, q_nums, query)
    assert checked is not None, f"Expected claim to pass, got reason: {reason}"
    assert reason is None


def test_calendar_year_qualifier_from_sibling_chunk_in_same_document():
    parents = _make_parents(
        {
            "chunk_index": 0,
            "document_id": "procurement-doc",
            "document_name": "procurement.pdf",
            "text": "รายงานสรุปการจัดซื้อจัดจ้าง ประจำปี 2565",
        },
        {
            "chunk_index": 1,
            "document_id": "procurement-doc",
            "document_name": "procurement.pdf",
            "text": "รายการพัสดุจำนวน 4 รายการได้รับการอนุมัติ",
        },
    )
    query = "ตามเอกสารปี 2565 มีพัสดุกี่รายการ?"
    q_nums = numbers(query) | thai_word_numbers(query) | english_word_numbers(query)
    claim = LeanClaim(
        text="ในปี 2565 มีพัสดุ 4 รายการได้รับการอนุมัติ",
        evidence=[1],  # Cites Quote 1 which points to source 2 (chunk_index 1)
    )
    draft = LeanDraft(
        claims=[claim],
        evidence=[LeanQuote(source=2, quote="พัสดุจำนวน 4 รายการได้รับการอนุมัติ")],
        status="answered",
        missing_fields=[],
    )
    draft.evidence[0]._unit_citation = True
    checked, reason = _check_claim(claim, draft, {1}, parents, q_nums, query)
    assert checked is not None, f"Expected claim to pass, got reason: {reason}"
    assert reason is None


def test_calendar_year_qualifier_rejected_when_document_year_mismatches():
    parents = _make_parents({
        "document_name": "financial_statement_2564.pdf",
        "text": "The annual revenue reached 500 million baht in year 2564.",
    })
    query = "ตามรายงานปี 2567 รายได้เป็นเท่าไร?"
    q_nums = numbers(query) | thai_word_numbers(query) | english_word_numbers(query)
    claim = LeanClaim(
        text="รายได้ประจำปี 2567 เท่ากับ 500 ล้านบาท",
        evidence=[1],
    )
    draft = LeanDraft(
        claims=[claim],
        evidence=[LeanQuote(source=1, quote="revenue reached 500 million baht.")],
        status="answered",
        missing_fields=[],
    )
    draft.evidence[0]._unit_citation = True
    checked, reason = _check_claim(claim, draft, {1}, parents, q_nums, query)
    assert checked is None
    assert reason == "unsupported_number"


def test_ce_calendar_year_qualifier_supported():
    parents = _make_parents({
        "document_name": "annual_report_2023.pdf",
        "text": "Total headcount was 150 employees.",
    })
    query = "In year 2023, what was the total headcount?"
    q_nums = numbers(query) | thai_word_numbers(query) | english_word_numbers(query)
    claim = LeanClaim(
        text="In year 2023, total headcount was 150 employees.",
        evidence=[1],
    )
    draft = LeanDraft(
        claims=[claim],
        evidence=[LeanQuote(source=1, quote="Total headcount was 150 employees.")],
        status="answered",
        missing_fields=[],
    )
    draft.evidence[0]._unit_citation = True
    checked, reason = _check_claim(claim, draft, {1}, parents, q_nums, query)
    assert checked is not None, f"Expected claim to pass, got reason: {reason}"
    assert reason is None
