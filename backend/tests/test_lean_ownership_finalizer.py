"""Terminal ownership checks cannot rely on a permissive semantic reviewer."""

import json
from dataclasses import replace

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification
from tests.test_lean_answer import planned, draft, reviewer


@pytest.mark.asyncio
@pytest.mark.parametrize("requested,other,fact", [
    ("Cedar Harbor", "Maple Harbor", "Maple Harbor closes at 9."),
    ("Lumen Laboratory", "Lumenite Laboratory", "Lumenite Laboratory stores 7 samples."),
])
async def test_wrong_subject_is_rejected_even_when_reviewer_accepts(requested, other, fact):
    p = planned(fact)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"subject": requested},
    )))
    review = reviewer(True)
    result = await lean.finalize_lean_response(draft(fact, fact), p, review_fn=review)
    assert result.rejection_reason == "lean_quote_not_in_source"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,wrong,correct", [
    ("Reviewer: Expedite delivery.\nApprover: Reject the purchase.", "Expedite delivery.", "Reject the purchase."),
    ("ผู้ตรวจสอบ: ตรวจอีกครั้ง\nผู้อนุมัติ: ปฏิเสธตัวอย่าง", "ตรวจอีกครั้ง", "ปฏิเสธตัวอย่าง"),
])
async def test_requested_role_cannot_inherit_other_role_note(source, wrong, correct):
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, scope={"role": "approver"},
    )))
    assert (await lean.finalize_lean_response(draft(correct, correct), p, review_fn=reviewer(True))).answer
    result = await lean.finalize_lean_response(draft(wrong, wrong), p, review_fn=reviewer(True))
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote", [
    ("Warehouse permit\n\nIssued at Cedar Dock.", "Issued at Cedar Dock."),
    ("Laboratory record\n\nValidated by Ember Clinic.", "Validated by Ember Clinic."),
])
async def test_declared_span_must_contain_exact_quote(source, quote):
    p = planned(source)
    payload = json.loads(draft(quote, quote))
    payload["evidence"][0]["span_id"] = "s1.b1"
    assert (await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True))).answer is None
    payload["evidence"][0]["span_id"] = "s1.b2"
    assert (await lean.finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True))).answer


def test_decoding_schema_has_distinct_bounded_reference_types():
    schema = lean._generation_schema(("signer",), source_count=2, span_ids=("s1.b1", "s2.b1"))
    quote = schema["$defs"]["LeanQuote"]
    assert quote["properties"]["source"]["maximum"] == 2
    assert quote["properties"]["span_id"]["enum"] == ["s1.b1", "s2.b1"]
    assert "span_id" in quote["required"]
    reference = schema["$defs"]["LeanClaim"]["properties"]["evidence"]["items"]
    assert reference["minimum"] == 1 and reference["maximum"] == 24
