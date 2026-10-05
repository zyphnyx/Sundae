"""Declared absence of every requested field cannot be factual delivery."""
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.services.grounded_answer import finalize_response_for_path
from app.services import lean_answer as lean
from tests.test_lean_answer import draft, planned


@pytest.mark.asyncio
@pytest.mark.parametrize("domain,source,question,field", [
    ("harbor", "The crane carries crates weighing 7 tonnes.", "What is the crane speed?", "speed"),
    ("orchard", "The orchard receives irrigation every 6 days.", "What is the nutrient acidity?", "acidity"),
])
@pytest.mark.parametrize("status", ["answered", "partial"])
async def test_every_requested_field_missing_rejects_before_review_and_delivery(monkeypatch, domain, source, question, field, status):
    p = planned(source, query=question)
    spec = AnswerSpecification(AnswerShape.SCALAR, operation="extract", allow_partial=True,
        requested_fields=(RequestedField(field, field, required=True),))
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    value = json.loads(draft(source, source))
    value.update(status=status, missing_fields=[field])
    review = AsyncMock(return_value=lean.SupportReview(supported=[True], query_satisfied=True, scope_complete=False))
    monkeypatch.setattr(lean, "review_lean_claims", review)
    result = await finalize_response_for_path(json.dumps(value), p, generation_trace={})
    assert not result.outcome.answered
    assert result.rejection_reason == "lean_query_unsatisfied"
    assert source not in result.answer and result.parent_chunks == ()
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("domain,source,field", [
    ("harbor", "The crane speed is 4 metres per second.", "speed"),
    ("orchard", "The nutrient acidity is pH 6.", "acidity"),
])
async def test_one_supported_requested_field_can_survive_a_missing_second_field(monkeypatch, domain, source, field):
    p = planned(source, query=f"Give the {domain} {field} and calibration fee")
    spec = AnswerSpecification(AnswerShape.SCALAR, operation="extract", allow_partial=True,
        requested_fields=(RequestedField(field, field, required=True), RequestedField("fee", "calibration fee")))
    p = replace(p, plan=replace(p.plan, answer_spec=spec))
    value = json.loads(draft(source, source))
    value.update(status="partial", missing_fields=["fee"])
    review = AsyncMock(return_value=lean.SupportReview(supported=[True], query_satisfied=True, scope_complete=False))
    monkeypatch.setattr(lean, "review_lean_claims", review)
    result = await finalize_response_for_path(json.dumps(value), p, generation_trace={})
    assert result.outcome.answered and source in result.answer
    assert result.rejection_reason is None
    review.assert_awaited_once()
