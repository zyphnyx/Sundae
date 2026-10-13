"""STATED_TOTAL_VS_CARDINALITY: finalization contracts, not live LLM evidence."""
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_count_derivation import count_plan


def payload(total, items, *, derivation=False, links=(1,), extra_evidence=()):
    claims = [{"text": total, "evidence": list(links), "entities": []},
              {"text": "Listed categories: " + ", ".join(items),
               "evidence": list(links), "entities": items}]
    if derivation:
        claims[0]["derivation"] = {"operation": "count", "items": items}
    return json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}, *extra_evidence],
        "claims": claims}, ensure_ascii=False)


def review_stub(accepted=True):
    async def review(_planned, draft):
        return lean.SupportReview(supported=[accepted] * len(draft.claims),
            entities_complete=[True] * len(draft.claims), query_satisfied=accepted,
            scope_complete=accepted, field_support={"total": [1], "items": [2]},
            items_supported=[[True] * len(c.derivation.items) if c.derivation else []
                             for c in draft.claims])
    return AsyncMock(side_effect=review)


@pytest.mark.asyncio
@pytest.mark.parametrize("source,total", [
    ("Total intake is 30 trainees. Courses: Carpentry 15, Pottery 10, Sewing 5.",
     "Total intake is 30 trainees."),
    ("รับผู้เข้าอบรมรวมสามสิบท่าน หลักสูตร: Carpentry, Pottery, Sewing",
     "รับผู้เข้าอบรมรวม 30 ท่าน"),
    ("Total intake is thirty trainees. Courses: Carpentry, Pottery, Sewing.",
     "Total intake is 30 trainees."),
])
async def test_stated_total_survives_recovery_and_finalization(source, total):
    review = review_stub()
    trace = {}
    result = await lean.finalize_lean_response(
        payload(total, ["Carpentry", "Pottery", "Sewing"]),
        count_plan(source, "What courses are offered and how many trainees are admitted?"),
        review_fn=review, trace=trace)
    assert result.answer and result.scope_complete and not result.partial
    assert total in result.answer
    assert review.await_args.args[1].claims[0].derivation is None
    assert not trace.get("_lean_private_count_derivation_recoveries")


@pytest.mark.asyncio
async def test_unstated_item_count_remains_derived():
    items = ["Iris Lane", "Owen Brook", "Vera Pine"]
    source = "Committee members: " + ", ".join(items)
    review = review_stub()
    result = await lean.finalize_lean_response(
        payload("There are 3 committee members.", items, derivation=True),
        count_plan(source, "How many committee members are there and who are they?"),
        review_fn=review)
    assert result.answer and result.scope_complete
    assert review.await_args.args[1].claims[0].derivation.items == items
    assert all(item in result.answer for item in items)


@pytest.mark.asyncio
async def test_scope_mismatch_requires_semantic_rejection():
    # This verifies propagation of a failed semantic verdict, not LLM detection.
    review = review_stub(False)
    result = await lean.finalize_lean_response(
        payload("Current intake is 30 trainees.", ["Pottery"]),
        count_plan("Archived project intake was 30 trainees. Course: Pottery.",
                   "What is the current project's total intake and courses?"),
        review_fn=review)
    review.assert_awaited_once()
    assert result.answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_binding", [False, True])
async def test_sum_or_uncited_items_rejected_before_review(missing_binding):
    items = ["Carpentry 15", "Pottery 10", "Sewing 5"]
    body = "Courses: " + ", ".join(items)
    source = "Training catalogue.\n\n" + body if missing_binding else body
    review = review_stub()
    raw = json.loads(payload("There are 30 trainees.", items, derivation=True,
        extra_evidence=({"source": 1, "span_id": "s1.b2"},) if missing_binding else ()))
    raw["claims"] = raw["claims"][:1]
    result = await lean.finalize_lean_response(
        json.dumps(raw),
        count_plan(source, "How many trainees are there and what courses exist?"),
        review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()
