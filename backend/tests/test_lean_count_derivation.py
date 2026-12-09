"""MISSING_COUNT_DERIVATION: synthetic committee and technical module lists."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport


EXAMPLES = [
    ("Committee members: Nora Gray, Mina West, Theo Vale, Luca Reed.",
     ["Nora Gray", "Mina West", "Theo Vale", "Luca Reed"],
     "There are 4 committee members.", "How many committee members are listed, and who are they?"),
    ("โมดูลที่ใช้งาน: ParserUnit, CacheUnit.", ["ParserUnit", "CacheUnit"],
     "จำนวนโมดูลที่ใช้งานคือ ๒ โมดูล", "มีโมดูลที่ใช้งานกี่รายการ และมีอะไรบ้าง"),
]


def count_plan(source, question, *other_sources):
    p = planned(source, *other_sources, query=question)
    return replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.RECORD, operation="count", cardinality="all",
        requested_fields=(RequestedField("total", "total eligible items", required=True),
                          RequestedField("items", "names of eligible items", required=True)),
    )))


def missing_count_payload(text, items, *, own_inventory=False):
    return {"evidence": [{"source": 1, "span_id": "s1.b1"}],
            "claims": [{"text": text, "evidence": [1], "entities": items if own_inventory else []},
                       {"text": "Listed items: " + ", ".join(items), "evidence": [1], "entities": items}],
            "status": "answered", "missing_fields": []}


def checking_review(*, complete=True, item_ok=True):
    async def review(_p, draft):
        derived = [i for i, c in enumerate(draft.claims, 1) if c.derivation is not None]
        value = lean.SupportReview(
            supported=[True] * len(draft.claims), entities_complete=[True] * len(draft.claims),
            items_supported=[[item_ok] * len(c.derivation.items) if c.derivation else [] for c in draft.claims],
            query_satisfied=True, scope_complete=complete,
            field_support={"total": derived, "items": list(range(1, len(draft.claims) + 1))},
        )
        return value
    return AsyncMock(side_effect=review)


@pytest.mark.asyncio
@pytest.mark.parametrize("source,items,text,question", EXAMPLES)
async def test_missing_derivation_recovers_companion_items_before_review(source, items, text, question):
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(missing_count_payload(text, items)),
        count_plan(source, question), review_fn=review)
    assert result.answer and text in result.answer and result.scope_complete and not result.partial
    review.assert_awaited_once()
    assert review.await_args.args[1].claims[0].derivation == lean.CountDerivation(operation="count", items=items)
    for item in items:
        assert f"  - {item} [1]" in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("source,items,text,question", EXAMPLES)
async def test_count_claim_own_inventory_can_supply_items(source, items, text, question):
    payload = missing_count_payload(text, items, own_inventory=True)
    payload["claims"] = payload["claims"][:1]
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question), review_fn=review)
    assert result.answer and all(f"  - {item} [1]" in result.answer for item in items)
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["too_few", "too_many", "duplicate", "ungrounded", "other_unit", "other_source", "invalid_unit"])
async def test_unproven_candidate_lists_cannot_recover_count(mutation):
    source, items, text, question = EXAMPLES[0]
    payload = missing_count_payload(text, items)
    if mutation == "too_few":
        payload["claims"][1]["entities"] = items[:-1]
    elif mutation == "too_many":
        source += " Omar Lane supervises."
        payload["claims"][1]["entities"] = items + ["Omar Lane"]
        payload["claims"][1]["text"] += ", Omar Lane"
    elif mutation == "duplicate":
        payload["claims"][1]["entities"] = [items[0], items[0], *items[2:]]
    elif mutation == "ungrounded":
        changed = [*items[:-1], "Luca Red"]
        payload["claims"][1]["entities"] = changed
        payload["claims"][1]["text"] = "Listed items: " + ", ".join(changed)
    else:
        payload["evidence"].append({"source": 2 if mutation == "other_source" else 1,
                                   "span_id": "s2.b1" if mutation == "other_source" else
                                              "s1.b99" if mutation == "invalid_unit" else "s1.b2"})
        payload["claims"][1]["evidence"] = [2]
        if mutation == "other_unit":
            source += "\n\n" + source
    p = count_plan(source, question, EXAMPLES[0][0])
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), p, review_fn=review)
    assert result.answer is None
    if review.await_count:
        assert not any(c.derivation for c in review.await_args.args[1].claims)


@pytest.mark.asyncio
@pytest.mark.parametrize("complete,item_ok", [(False, True), (True, False)])
async def test_recovered_items_still_require_item_and_total_scope_review(complete, item_ok):
    source, items, text, question = EXAMPLES[0]
    result = await lean.finalize_lean_response(json.dumps(missing_count_payload(text, items)),
        count_plan(source, question), review_fn=checking_review(complete=complete, item_ok=item_ok))
    assert result.answer is None and result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_recovery_does_not_replace_an_explicit_wrong_derivation():
    source, items, text, question = EXAMPLES[0]
    payload = missing_count_payload(text, items)
    payload["claims"][0]["derivation"] = {"operation": "count", "items": items[:-1]}
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question),
        review_fn=checking_review())
    assert result.answer is None and result.rejection_reason == "lean_required_scope_incomplete"


@pytest.mark.asyncio
async def test_ordinary_quantity_is_not_reinterpreted_as_item_count():
    source, items, _, question = EXAMPLES[0]
    payload = missing_count_payload("The annual fee is 4 credits.", items)
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question), review_fn=review)
    assert result.answer is None
    assert not any(c.derivation for c in review.await_args.args[1].claims)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "-4", "4.5", "51"])
async def test_invalid_integer_totals_are_not_recovered(value):
    source, items, _, question = EXAMPLES[0]
    payload = missing_count_payload(f"There are {value} committee members.", items)
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question), review_fn=review)
    assert result.answer is None
    assert not any(c.derivation for c in review.await_args.args[1].claims)


@pytest.mark.asyncio
async def test_split_inventory_requires_count_to_cite_both_units():
    _, items, text, question = EXAMPLES[0]
    source = "Committee members: " + ", ".join(items[:2]) + ".\n\nContinued members: " + ", ".join(items[2:]) + "."
    payload = missing_count_payload(text, items)
    payload["evidence"].append({"source": 1, "span_id": "s1.b2"})
    payload["claims"][0]["evidence"] = [1, 2]
    payload["claims"][1:] = [
        {"text": "Listed items: " + ", ".join(part), "entities": part, "evidence": [i]}
        for i, part in enumerate([items[:2], items[2:]], 1)
    ]
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question), review_fn=review)
    assert result.answer and result.scope_complete
    assert review.await_args.args[1].claims[0].derivation.items == items
    review.assert_awaited_once()


@pytest.mark.asyncio
async def test_quotation_request_does_not_gain_inferred_count_items():
    source, items, text, _ = EXAMPLES[0]
    payload = missing_count_payload(text, items)
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload),
        count_plan(source, "Quote the exact committee member count and list."), review_fn=review)
    assert result.answer is None
    review.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_quote_recovery_cannot_bypass_disabled_count_review(monkeypatch):
    source, items, text, question = EXAMPLES[0]
    payload = missing_count_payload(text, items)
    payload["evidence"] = [{"source": 1, "quote": source}]
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        rag_lean_max_claims=20, rag_lean_semantic_review=False))
    review = checking_review()
    result = await lean.finalize_lean_response(json.dumps(payload), count_plan(source, question), review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_count_review_required"
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source,items,text,question", EXAMPLES)
async def test_generation_explicitly_requests_count_derivation(monkeypatch, source, items, text, question):
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(missing_count_payload(text, items))}}])
    await lean.generate_lean_response(count_plan(source, question))
    prompt = calls[0]["messages"][0]["content"]
    assert "count and a list" in prompt
    assert '"derivation":{"operation":"count","items":["verbatim item"]}' in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("source,items,text,question", EXAMPLES)
async def test_reviewer_format_requires_exact_item_flags_for_each_claim(monkeypatch, source, items, text, question):
    response = {"absence_claims": [], "supported": [True, True], "query_satisfied": True, "scope_complete": True,
                "status": "answered", "entity_mentions": [[], []],
                "items_supported": [[True] * len(items), []], "field_support": {"total": [1], "items": [1, 2]}}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(response)}}])
    result = await lean.finalize_lean_response(json.dumps(missing_count_payload(text, items)), count_plan(source, question))
    assert result.answer and result.scope_complete
    assert len(calls) == 1
    schema = calls[0]["format"]["properties"]["items_supported"]
    assert [(s["minItems"], s["maxItems"]) for s in schema["prefixItems"]] == [(len(items), len(items)), (0, 0)]
    assert "items" not in schema
    assert schema["minItems"] == schema["maxItems"] == 2
    assert f"Required items_supported lengths in claim order: [{len(items)}, 0]" in calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source,items,text,question", EXAMPLES)
async def test_count_review_preserves_source_annotations_and_independent_checks(monkeypatch, source, items, text, question):
    response = {"absence_claims": [], "supported": [True, True], "query_satisfied": True, "scope_complete": True,
                "status": "answered", "entity_mentions": [[], []],
                "items_supported": [[True] * len(items), []], "field_support": {"total": [1], "items": [1, 2]}}
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": json.dumps(response)}}])
    payload = missing_count_payload(text, items)
    payload["evidence"].append({"source": 1, "span_id": "s1.b2"})
    for claim in payload["claims"]:
        claim["evidence"] = [1, 2]
    for i, item in enumerate(items):
        source = source.replace(item, item + ("¹" if i % 2 else "²"))
    result = await lean.finalize_lean_response(json.dumps(payload),
        count_plan("Register heading.\n\n" + source, question))
    assert result.answer and result.scope_complete
    body = json.loads(calls[0]["messages"][1]["content"])
    assert body["draft"]["evidence"][1]["quote"] == source
    assert body["draft"]["claims"][0]["derivation"]["items"] == items
    assert "adjacent footnote or list annotations" in calls[0]["messages"][0]["content"]
    assert "verify those independently" in calls[0]["messages"][0]["content"]
