"""COUNT_DERIVATION_CAPABILITY_LEAK: scope count-only generation fields."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned


def _capture_generation(monkeypatch, responses):
    calls = []
    remaining = list(responses)

    async def complete(messages, schema, **kwargs):
        calls.append({"messages": deepcopy(messages), "format": deepcopy(schema), **kwargs})
        content, finish_reason = remaining.pop(0)
        return lean._ChatCompletion(content, finish_reason)

    monkeypatch.setattr(lean, "_chat_completion", complete)
    return calls


def _fact_plan(source: str, question: str, fields: tuple[str, ...]):
    value = planned(source, query=question)
    requested = tuple(RequestedField(key, key.replace("_", " "), required=True) for key in fields)
    return replace(value, plan=replace(value.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="extract", cardinality="one", requested_fields=requested,
    )))


def _direct_payload(text: str) -> dict:
    return {
        "claims": [{"text": text, "spans": ["s1.b1"], "entities": []}],
        "status": "answered",
        "missing_fields": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "question", "fields", "answer"), [
    (
        "The nursery handbook is revision 7 and is published by Greenhouse Council.",
        "What revision is the nursery handbook, and who publishes it?",
        ("revision", "publisher"),
        "The nursery handbook is revision 7 and is published by Greenhouse Council.",
    ),
    (
        "The freight policy takes effect on 5 March 2032 and is owned by Harbor Office.",
        "When does the freight policy take effect, and which office owns it?",
        ("effective_date", "owner"),
        "The freight policy takes effect on 5 March 2032 and is owned by Harbor Office.",
    ),
])
async def test_non_count_records_do_not_expose_count_derivation(
    monkeypatch, source, question, fields, answer,
):
    calls = _capture_generation(monkeypatch, [
        (json.dumps(_direct_payload(answer)), "stop"),
    ])

    raw = await lean.generate_lean_response(_fact_plan(source, question, fields))

    assert raw
    assert not lean._count_derivation_allowed(_fact_plan(source, question, fields))
    claim_schema = calls[0]["format"]["$defs"]["LeanClaim"]
    assert "derivation" not in claim_schema["properties"]
    assert calls[0]["messages"][0]["content"].startswith(lean._GENERATION_PROMPT)
    assert '"derivation":{"operation":"count"' not in calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_non_count_truncation_retry_reuses_schema_without_derivation(monkeypatch):
    source = "Depot Delta opens on 8 June 2034 and is managed by Transit Office."
    plan = _fact_plan(source, "When does Depot Delta open, and who manages it?", ("date", "manager"))
    calls = _capture_generation(monkeypatch, [
        ('{"claims":[', "length"),
        (json.dumps(_direct_payload(source)), "stop"),
    ])

    raw = await lean.generate_lean_response(plan)

    assert raw and len(calls) == 2
    assert all("derivation" not in call["format"]["$defs"]["LeanClaim"]["properties"] for call in calls)


def test_count_and_ambiguous_intent_retain_derivation_capability():
    explicit = _fact_plan(
        "Approved sheds: Elm, Fir, Pine.",
        "How many approved sheds are listed?",
        ("total",),
    )
    planned_count = replace(explicit, plan=replace(explicit.plan, answer_spec=AnswerSpecification(
        AnswerShape.SCALAR, operation="count",
    )))
    ambiguous = replace(explicit, plan=replace(explicit.plan, standalone_query="Inspect the inventory.",
                                               answer_spec=AnswerSpecification(
                                                   AnswerShape.SCALAR, operation="custom_operation")))

    for value in (explicit, planned_count, ambiguous):
        assert lean._count_derivation_allowed(value)
        schema = lean._generation_schema(unit_ids=("s1.b1",), direct_spans=True,
                                         allow_count_derivation=True)
        assert "derivation" in schema["$defs"]["LeanClaim"]["properties"]
    assert '"derivation":{"operation":"count"' in lean._generation_prompt(planned_count)


@pytest.mark.asyncio
async def test_explicit_non_count_derivation_still_fails_closed_at_verifier():
    source = "The orchard permit is revision 9 and is issued by Valley Office."
    plan = _fact_plan(source, "What revision is the orchard permit, and who issues it?",
                      ("revision", "issuer"))
    payload = {
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{
            "text": source,
            "evidence": [1],
            "entities": ["Valley Office"],
            "derivation": {"operation": "count", "items": ["revision 9", "Valley Office"]},
        }],
        "status": "answered",
        "missing_fields": [],
    }
    review = AsyncMock()

    result = await lean.finalize_lean_response(json.dumps(payload), plan, review_fn=review)

    assert result.rejection_reason == "lean_invalid_count_derivation"
    review.assert_not_awaited()
