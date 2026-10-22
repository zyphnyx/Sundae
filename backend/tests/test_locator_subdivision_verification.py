"""Tests for structural locator subdivision verification in lean claims.

Failure class: SUB_LOCATOR_ORDINAL_UNIT_VERIFICATION_MISMATCH.
Offline contracts cover synthetic Harbor and Orchard inputs.
"""
from decimal import Decimal
import pytest

from app.services.lean_answer import LeanClaim, LeanDraft, LeanQuote
from app.services.lean_verification import check_claim, numbers
from app.services.rag_pipeline import RetrievedParentChunk


def _make_parent(text: str, parent_id: str = "p1") -> RetrievedParentChunk:
    return RetrievedParentChunk(
        id=parent_id,
        text=text,
        chunk_index=0,
        document_id="doc_harbor",
        document_name="harbor_regulations.pdf",
    )


def test_synthetic_english_section_subdivision_permitted():
    """Verify Section 42(3) allows the qualified subdivision when anchored and confirmed."""
    parent = _make_parent(
        "Section 42\n"
        "(1) General permits require 100 dollars.\n"
        "(2) Commercial permits require 300 dollars.\n"
        "(3) Industrial permits under this section shall be 500 dollars."
    )
    heading_quote = LeanQuote(source=1, quote="Section 42", span_id="s1.b1")
    body_quote = LeanQuote(
        source=1,
        quote="Industrial permits under this section shall be 500 dollars.",
        span_id="s1.b4",
    )
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = (
        "Under Section 42(3) of the Harbor Safety Code, "
        "the industrial permit fee is 500 dollars."
    )
    question = (
        "Under Section 42(3) of the Harbor Safety Code, "
        "what is the industrial permit fee?"
    )

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is not None, f"Expected claim to pass, failed with {reason}"
    assert reason is None


def test_synthetic_thai_article_subdivision_permitted():
    """Verify ข้อ 18(2) allows the qualified subdivision when anchored and confirmed."""
    parent = _make_parent(
        "ข้อ 18\n"
        "(1) การขออนุญาตทั่วไป\n"
        "(2) เจ้าหน้าที่ต้องดำเนินการตรวจสอบให้แล้วเสร็จภายใน 30 วัน"
    )
    heading_quote = LeanQuote(source=1, quote="ข้อ 18", span_id="s1.b1")
    body_quote = LeanQuote(
        source=1,
        quote="เจ้าหน้าที่ต้องดำเนินการตรวจสอบให้แล้วเสร็จภายใน 30 วัน",
        span_id="s1.b3",
    )
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = "ตาม ข้อ 18(2) เจ้าหน้าที่ต้องดำเนินการตรวจสอบให้แล้วเสร็จภายใน 30 วัน"
    question = "ตาม ข้อ 18(2) เจ้าหน้าที่ต้องตรวจสอบให้แล้วเสร็จภายในกี่วัน"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is not None, f"Expected claim to pass, failed with {reason}"
    assert reason is None


def test_synthetic_thai_statutory_paragraph_subdivision_permitted():
    """Verify มาตรา 15 วรรค 2 allows the qualified paragraph when anchored and confirmed."""
    parent = _make_parent(
        "มาตรา 15\n"
        "การจดทะเบียนสิทธิให้อยู่ในอำนาจของนายทะเบียน\n"
        "วรรค 2 ค่าธรรมเนียมการโอนให้เรียกเก็บในอัตรา 200 บาท"
    )
    heading_quote = LeanQuote(source=1, quote="มาตรา 15", span_id="s1.b1")
    body_quote = LeanQuote(
        source=1,
        quote="ค่าธรรมเนียมการโอนให้เรียกเก็บในอัตรา 200 บาท",
        span_id="s1.b3",
    )
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = "ตาม มาตรา 15 วรรค 2 ค่าธรรมเนียมการโอนคือ 200 บาท"
    question = "ตาม มาตรา 15 วรรค 2 มีค่าธรรมเนียมการโอนเท่าใด"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is not None, f"Expected claim to pass, failed with {reason}"
    assert reason is None


def test_synthetic_subdivision_not_in_parent_rejected():
    """Verify Section 42(9) is rejected if subdivision 9 is not in the cited parent text."""
    parent = _make_parent(
        "Section 42\n"
        "(1) General permits require 100 dollars.\n"
        "(2) Commercial permits require 300 dollars.\n"
        "(3) Industrial permits under this section shall be 500 dollars."
    )
    heading_quote = LeanQuote(source=1, quote="Section 42", span_id="s1.b1")
    body_quote = LeanQuote(
        source=1,
        quote="Industrial permits under this section shall be 500 dollars.",
        span_id="s1.b4",
    )
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = "Under Section 42(9), the industrial permit fee is 500 dollars."
    question = "Under Section 42(9), what is the industrial permit fee?"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is None
    assert reason == "unsupported_number"


def test_synthetic_parent_heading_not_cited_rejected():
    """Verify Section 42(3) is rejected if parent ordinal 42 is not admitted in evidence."""
    parent = _make_parent(
        "Section 10\n"
        "(3) Industrial permits under this section shall be 500 dollars."
    )
    heading_quote = LeanQuote(source=1, quote="Section 10", span_id="s1.b1")
    body_quote = LeanQuote(
        source=1,
        quote="Industrial permits under this section shall be 500 dollars.",
        span_id="s1.b2",
    )
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = "Under Section 42(3), the industrial permit fee is 500 dollars."
    question = "Under Section 42(3), what is the industrial permit fee?"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is None
    assert reason == "unsupported_number"


def test_synthetic_claim_subdivision_mismatch_rejected():
    """Verify claim asserting (4) when question requested (3) is rejected."""
    parent = _make_parent(
        "Section 42\n"
        "(3) Fee is 500 dollars.\n"
        "(4) Fee is 500 dollars."
    )
    heading_quote = LeanQuote(source=1, quote="Section 42", span_id="s1.b1")
    body_quote = LeanQuote(source=1, quote="Fee is 500 dollars.", span_id="s1.b2")
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    claim_text = "Under Section 42(4), the industrial permit fee is 500 dollars."
    question = "Under Section 42(3), what is the industrial permit fee?"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is None
    assert reason == "unsupported_number"


def test_synthetic_arbitrary_count_not_treated_as_locator():
    """Verify question asking about 3 dollars does not admit 3 as a locator."""
    parent = _make_parent(
        "Section 42\n"
        "Fee is 500 dollars. There were 3 inspections."
    )
    heading_quote = LeanQuote(source=1, quote="Section 42", span_id="s1.b1")
    body_quote = LeanQuote(source=1, quote="Fee is 500 dollars.", span_id="s1.b2")
    heading_quote._unit_citation = True
    body_quote._unit_citation = True

    # Question mentions 3, but as an amount, not a locator subdivision
    claim_text = "Under Section 42, the fee increased by 3 dollars to 500 dollars."
    question = "Did Section 42 increase the fee by 3 dollars to 500 dollars?"

    claim = LeanClaim(text=claim_text, evidence=[1, 2], entities=[])
    draft = LeanDraft(claims=[claim], evidence=[heading_quote, body_quote], status="answered", missing_fields=[])

    checked, reason = check_claim(
        claim=claim,
        draft=draft,
        valid_quotes={1, 2},
        parents=[parent],
        question_numbers=numbers(question),
        planned_question=question,
    )
    assert checked is None
    assert reason == "unsupported_number"
