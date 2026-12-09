"""RETAINED_SCOPE: synthetic equipment and nursery cases, no evaluation data."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned, reviewer
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ("Freezer", "temperature", "Freezer temperature is -24 C."),
    ("Nursery", "capacity", "Nursery capacity is 7 trays."),
]


def strict_plan(source, subject, field):
    p = planned(source, query=f"Give all recorded {field} values for the {subject.lower()}.")
    return replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS, operation="extract", cardinality="all",
        requested_fields=(RequestedField(field, field, required=True),),
    )))


def payload(source, *texts, missing=()):
    return json.dumps({"status": "answered", "missing_fields": list(missing),
        "evidence": [{"source": 1, "quote": source}],
        "claims": [{"text": text, "evidence": [1]} for text in texts]})


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_irrelevant_deterministic_drop_preserves_complete_strict_answer(subject, field, source):
    review = reviewer(True)
    review.return_value.auxiliary_drops = [1]
    trace = {}
    result = await lean.finalize_lean_response(
        payload(source, source, "Delivery costs 99 credits."),
        strict_plan(source, subject, field), trace=trace, review_fn=review,
    )
    assert result.answer == f"- {source} [1]"
    assert not result.partial and result.scope_complete and result.query_satisfied
    assert result.rejection_reason is None
    assert result.dropped == (("Delivery costs 99 credits.", "unsupported_number"),)
    assert len(review.await_args.args[1].claims) == 1
    assert trace["lean_dropped_claims"] == list(result.dropped)


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_semantic_drop_uses_one_review_and_retained_field_support(subject, field, source):
    review = reviewer(True, False)
    review.return_value = review.return_value.model_copy(update={"field_support": {field: [1]}})
    review.return_value.auxiliary_claims = [2]
    result = await lean.finalize_lean_response(
        payload(source, source, f"{subject} requires continuous attendance."),
        strict_plan(source, subject, field), review_fn=review,
    )
    assert result.answer == f"- {source} [1]"
    assert result.scope_complete and not result.partial
    review.assert_awaited_once()
    assert len(review.await_args.args[1].claims) == 2
    assert result.dropped[0][1] == "claim_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_missing_required_field_still_rejects_after_auxiliary_drop(subject, field, source):
    p = strict_plan(source, subject, field)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec,
        requested_fields=p.plan.answer_spec.requested_fields + (
            RequestedField("inspection", "inspection interval", required=True),))))
    result = await lean.finalize_lean_response(
        payload(source, source, "Delivery costs 99 credits.", missing=("inspection",)),
        p, review_fn=reviewer(True, complete=False),
    )
    assert result.answer is None
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_required_coverage_lost_during_semantic_pruning_cannot_use_stale_verdict(subject, field, source):
    review = reviewer(False, True)
    review.return_value = review.return_value.model_copy(update={"field_support": {field: [1]}})
    result = await lean.finalize_lean_response(
        payload(source, source, f"{subject} requires continuous attendance."),
        strict_plan(source, subject, field), review_fn=review,
    )
    assert result.answer is None
    assert result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_multiple_auxiliary_drops_never_trigger_another_review():
    source = "Freezer temperature is -24 C."
    review = reviewer(True, False, False)
    review.return_value = review.return_value.model_copy(update={"field_support": {"temperature": [1]}})
    review.return_value.auxiliary_claims = [2, 3]
    result = await lean.finalize_lean_response(
        payload(source, source, "Inspection is required.", "Attendance is required."),
        strict_plan(source, "Freezer", "temperature"), review_fn=review,
    )
    assert result.answer == f"- {source} [1]"
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_declared_missing_required_field_is_not_overridden_by_complete_review(subject, field, source):
    p = strict_plan(source, subject, field)
    p = replace(p, plan=replace(p.plan, answer_spec=replace(p.plan.answer_spec,
        requested_fields=p.plan.answer_spec.requested_fields + (
            RequestedField("inspection", "inspection interval", required=True),))))
    result = await lean.finalize_lean_response(
        payload(source, source, missing=("inspection",)), p, review_fn=reviewer(True),
    )
    assert result.answer is None
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,items,other", [
    ("freezer", ["Cobalt", "Jade", "Amber"], "Inspection is required."),
    ("nursery", ["Basil", "Mint", "Sage"], "Watering is required."),
])
async def test_rejected_required_count_cannot_be_replaced_by_an_unrelated_fact(subject, items, other):
    source = f"Approved {subject} items: {', '.join(items)}. {other}"
    p = planned(source, query=f"How many approved {subject} items are there?")
    raw = json.loads(payload(source, "There are 2 approved items.", other))
    raw["claims"][0]["derivation"] = {"operation": "count", "items": items}
    result = await lean.finalize_lean_response(json.dumps(raw), p, review_fn=reviewer(True))
    assert result.answer is None
    assert result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_single_review_compacts_unit_links_and_retains_source_ownership():
    first = "Cold room temperature is -24 C."
    second = "Warm room temperature is 7 C."
    p = planned(first, second, query="List all recorded warm room temperatures.")
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORDS, operation="extract", cardinality="all")))
    raw = json.dumps({"status": "answered", "missing_fields": [], "evidence": [
        {"source": 1, "span_id": "s1.b1"}, {"source": 2, "span_id": "s2.b1"}],
        "claims": [{"text": first, "evidence": [1], "entities": []},
                   {"text": second, "evidence": [2], "entities": []}]})
    review = unit_review(False, True)
    review.return_value.auxiliary_claims = [1]
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    review.assert_awaited_once()
    assert result.answer == f"- {second} [1]"
    assert result.parents == (p.rag_result.parent_chunks[1],)


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_missing_field_support_after_pruning_cannot_assert_complete_scope(subject, field, source):
    review = reviewer(True, False)
    result = await lean.finalize_lean_response(
        payload(source, source, f"{subject} requires continuous attendance."),
        strict_plan(source, subject, field), review_fn=review,
    )
    assert result.answer is None and result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_independent_reviews_record_total_review_time(monkeypatch):
    source = "Freezer temperature is -24 C."
    p = strict_plan(source, "Freezer", "temperature")
    value = lean.LeanDraft.model_validate_json(payload(source, source))
    clock = Mock(side_effect=[1.0, 1.005, 2.0, 2.007])
    monkeypatch.setattr(lean, "time", SimpleNamespace(perf_counter=clock))
    raw = json.dumps({"absence_claims": [], "supported": [True], "query_satisfied": True,
        "scope_complete": True, "status": "answered", "collection_complete": True})
    monkeypatch.setattr(lean, "_chat", AsyncMock(return_value=raw))
    trace = {}
    await lean.review_lean_claims(p, value, trace=trace)
    await lean.review_lean_claims(p, value, trace=trace)
    assert trace["lean_stage_timings_ms"]["review"] == 12.0


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_single_review_requests_bounded_required_field_references(monkeypatch, subject, field, source):
    p = strict_plan(source, subject, field)
    draft = lean.LeanDraft.model_validate_json(payload(source, source))
    response = json.dumps({"absence_claims": [], "supported": [True], "query_satisfied": True,
        "scope_complete": True, "status": "answered", "collection_complete": True,
        "field_support": {field: [1]}})
    chat = AsyncMock(return_value=response)
    monkeypatch.setattr(lean, "_chat", chat)
    result = await lean.review_lean_claims(p, draft)
    chat.assert_awaited_once()
    schema = chat.await_args.args[1]
    assert "field_support" in schema["required"]
    fields = schema["properties"]["field_support"]
    assert fields["required"] == [field] and not fields["additionalProperties"]
    assert fields["properties"][field]["items"]["maximum"] == 1
    assert result.field_support == {field: [1]}


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,field,source", EXAMPLES)
async def test_empty_required_field_references_reject_stale_complete_verdict(subject, field, source):
    review = reviewer(True)
    review.return_value = review.return_value.model_copy(update={"field_support": {field: []}})
    result = await lean.finalize_lean_response(payload(source, source),
        strict_plan(source, subject, field), review_fn=review)
    assert result.rejection_reason == "lean_required_scope_incomplete"
    review.assert_awaited_once()
