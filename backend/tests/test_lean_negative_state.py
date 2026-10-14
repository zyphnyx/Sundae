"""NEGATIVE_REFUSAL_STATE: synthetic vault and pantry requests, no evaluation data."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_outcome import AnswerOutcome
from app.services.grounded_answer import finalize_response_for_path
from tests.test_lean_answer import draft, planned, reviewer
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_refusal_utils_absence import ABSENCES


EXAMPLES = [
    ("The seed vault contains 7 shelves.", "What is the seed vault humidity?",
     "No humidity information was found in the supplied documents."),
    ("The pantry shelves are green.", "What is the pantry inspection date?",
     "No pantry inspection date information was found in the supplied documents."),
]


def absence_review():
    value = {"supported": [False], "query_satisfied": False,
        "scope_complete": False, "status": "not_found"}
    return AsyncMock(return_value=SimpleNamespace(**value, model_dump=lambda: value))


@pytest.mark.asyncio
@pytest.mark.parametrize("source,question,absence", EXAMPLES)
async def test_reviewed_absence_is_a_refusal_even_when_generator_says_answered(monkeypatch, source, question, absence):
    p = planned(source, query=question)
    review = absence_review()
    monkeypatch.setattr(lean, "review_lean_claims", review)
    raw = draft(absence, source)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.refused and result.answer is None
    assert result.rejection_reason is None and result.parents == ()
    trace = {}
    delivered = await finalize_response_for_path(raw, p, generation_trace=trace)
    assert delivered.outcome is AnswerOutcome.REFUSED
    assert delivered.outcome.refused and not delivered.outcome.answered
    assert delivered.parent_chunks == () and delivered.rejection_reason is None
    assert trace["lean_support"]["status"] == "not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("absence", ["ไม่พบข้อมูลในเอกสาร", "ไม่มีข้อมูล"])
async def test_existing_pure_absence_wording_has_refusal_status(absence):
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft(absence, "The pantry shelves are green."),
        planned("The pantry shelves are green.", query="What is the pantry inspection date?"),
        review_fn=review,
    )
    assert result.refused and result.answer is None and result.rejection_reason is None
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,question", [
    ("No visitors are permitted in the seed vault.", "Are visitors permitted in the seed vault?"),
    ("No pesticides are used in the nursery.", "Are pesticides used in the nursery?"),
])
async def test_grounded_negative_fact_remains_an_answer(source, question):
    result = await lean.finalize_lean_response(
        draft(source, source), planned(source, query=question), review_fn=reviewer(True),
    )
    assert result.answer and source in result.answer
    assert not result.refused and result.query_satisfied


@pytest.mark.asyncio
async def test_quoted_refusal_phrase_is_factual_content_for_a_quotation_request():
    source = "ไม่พบข้อมูลในเอกสาร"
    result = await lean.finalize_lean_response(
        draft(source, source), planned(source, query="Quote the printed notice verbatim."),
        review_fn=reviewer(True),
    )
    assert result.answer == f"- {source} [1]" and not result.refused


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["ไม่พบข้อมูลในเอกสาร", "ไม่มีข้อมูล"])
async def test_extracted_notice_remains_content_without_a_quote_keyword(source):
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft(source, source), planned(source, query="What message is printed on the pantry notice?"),
        review_fn=review,
    )
    assert result.answer == f"- {source} [1]" and not result.refused
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_refusal_prefix_does_not_hide_a_substantive_answer():
    source = "The pantry has green shelves."
    text = "ไม่มีข้อมูล แต่ชั้นวางในห้องเก็บอาหารเป็นสีเขียว"
    review = reviewer(True)
    result = await lean.finalize_lean_response(
        draft(text, source), planned(source, query="What colour are the pantry shelves?"),
        review_fn=review,
    )
    assert result.answer and not result.refused
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,question,absence", EXAMPLES)
async def test_real_review_schema_requests_explicit_answer_disposition(monkeypatch, source, question, absence):
    value = {"supported": [False], "query_satisfied": False,
        "scope_complete": False, "status": "not_found"}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(value)}}])
    result = await lean.finalize_lean_response(draft(absence, source), planned(source, query=question))
    assert result.refused and result.rejection_reason is None
    assert "status" in calls[0]["format"]["required"]
    assert calls[0]["format"]["properties"]["status"]["enum"] == ["answered", "partial", "not_found"]


@pytest.mark.asyncio
@pytest.mark.parametrize("absence,question", ABSENCES)
async def test_natural_thai_absence_has_canonical_refusal_without_review(monkeypatch, absence, question):
    source = "The nursery shelves are green."
    p = planned(source, "The vault contains cedar trays.", query=question)
    review = AsyncMock(side_effect=AssertionError("A pure absence response needs no model review"))
    monkeypatch.setattr(lean, "review_lean_claims", review)
    result = await finalize_response_for_path(draft(absence, source), p, generation_trace={})
    assert result.outcome is AnswerOutcome.REFUSED and not result.outcome.answered
    assert result.parent_chunks == () and result.rejection_reason is None
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_retained_refusal_after_pruning_unsupported_claim():
    source = "The nursery shelves are green."
    p = planned(source, query="Is there a blue pine seedling in the nursery?")
    # Claim 1 is unsupported hallucination, Claim 2 is pure refusal
    raw = json.dumps({
        "evidence": [{"source": 1, "quote": "The nursery shelves are green."}],
        "claims": [
            {"text": "The nursery has blue pine seedlings.", "evidence": [1], "entities": []},
            {"text": "ไม่พบข้อมูลในเอกสาร", "evidence": [1], "entities": []},
        ],
        "status": "answered",
        "missing_fields": [],
    })
    # Reviewer marks claim 1 as unsupported, claim 2 as supported
    value = {"supported": [False, True], "query_satisfied": True, "scope_complete": True, "status": "answered"}
    mock_rev = AsyncMock(return_value=SimpleNamespace(**value, model_dump=lambda: value))
    result = await lean.finalize_lean_response(raw, p, review_fn=mock_rev)
    assert result.refused and result.answer is None and result.rejection_reason is None
