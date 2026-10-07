from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.services.answer_spec import AnswerShape, AnswerSpecification
from app.services.lean_answer import finalize_lean_response
from tests.test_lean_answer import draft, planned, reviewer


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim", [
    ("Pump name\nWorkshop location\nValve owner\nMaintenance schedule\nInspection record", "The pump pressure is 5 bar."),
    ("Orchard entrance\nTicket desk\nVisitor queue", "The orchard fee is 3 dollars."),
])
async def test_arbitrary_quote_lines_do_not_prove_measurements(source, claim):
    result = await finalize_lean_response(draft(claim, source), planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
@pytest.mark.parametrize("first,second,claim", [
    ("Mango tank uses steel.", "Olive tank pressure is 7 bar.", "Mango tank pressure is 7 bar."),
    ("The orchard tour runs daily.", "The museum ticket costs 9 dollars.", "The orchard tour costs 9 dollars."),
])
async def test_unlinked_other_entity_cannot_supply_missing_number(first, second, claim):
    payload = {"evidence": [{"source": 1, "quote": first}, {"source": 2, "quote": second}],
               "claims": [{"text": claim, "evidence": [1]}], "status": "answered", "missing_fields": []}
    result = await finalize_lean_response(json.dumps(payload), planned(first, second), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_unsupported_number"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote", [
    ("Reviewer: Schedule delivery today.\nApprover: Reject the request.", "Reviewer: Schedule delivery today.\nReject the request."),
    ("Lab valve must\nnot\nopen during cleaning.", "Lab valve must\nopen during cleaning."),
])
async def test_quote_cannot_skip_role_or_negation(source, quote):
    result = await finalize_lean_response(draft(quote, quote), planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quote", [
    ("☐ Conditional purchase approval", "☑ Conditional purchase approval"),
    ("☐ Laboratory sample accepted", "☑ Laboratory sample accepted"),
])
async def test_quote_preserves_unchecked_checkbox(source, quote):
    result = await finalize_lean_response(draft(quote, quote), planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_quote_not_in_source"


@pytest.mark.asyncio
@pytest.mark.parametrize("members,label", [
    (["Willow", "Birch", "Ash"], "inventory bins"),
    (["Serum", "Plasma", "Tissue"], "laboratory samples"),
])
async def test_explicit_distinct_count_remains_supported(members, label):
    source = f"Approved {label}: " + ", ".join(members) + "."
    payload = json.loads(draft(f"There are 3 approved {label}.", source))
    payload["claims"][0]["derivation"] = {"operation": "count", "items": members}
    p = planned(source, query=f"How many approved {label} are there?")
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(AnswerShape.SCALAR, operation="count")))
    assert (await finalize_lean_response(json.dumps(payload), p, review_fn=reviewer(True, items_supported=[[True]*len(members)]))).answer


@pytest.mark.asyncio
@pytest.mark.parametrize("source,claim,items", [
    ("Pump name\nWorkshop location\nValve owner", "The pump pressure is 3 bar.", ["Pump name", "Workshop location", "Valve owner"]),
    ("Orchard entrance\nTicket desk", "The orchard fee is 2 dollars.", ["Orchard entrance", "Ticket desk"]),
])
async def test_explicit_count_derivation_cannot_be_used_as_measurement(source, claim, items):
    payload = json.loads(draft(claim, source))
    payload["claims"][0]["derivation"] = {"operation": "count", "items": items}
    result = await finalize_lean_response(json.dumps(payload), planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_invalid_count_derivation"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,correct,incorrect", [
    ("Warehouse fee is one hundred and twenty-five dollars.", "Warehouse fee is 125 dollars.", "Warehouse fee is 1 dollar."),
    ("The laboratory stores two hundred samples.", "The laboratory stores 200 samples.", "The laboratory stores 2 samples."),
])
async def test_compound_word_number_cannot_supply_a_component(source, correct, incorrect):
    assert (await finalize_lean_response(draft(correct, source), planned(source), review_fn=reviewer(True))).answer
    result = await finalize_lean_response(draft(incorrect, source), planned(source), review_fn=reviewer(True))
    assert result.rejection_reason == "lean_unsupported_number"
