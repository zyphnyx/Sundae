"""CITATION_SCOPE_LEAK: support review is bound to each cited source unit."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned


EXAMPLES = (
    (
        "Nursery irrigation is inspected on Thursday.",
        "The seedling room uses filtered water.",
    ),
    (
        "Freight seals are audited every fourteen days.",
        "The loading bay has a blue safety gate.",
    ),
)


def _unit_draft(*, claim: str, cited_quote: str) -> lean.LeanDraft:
    quote = lean.LeanQuote(source=1, span_id="s1.b1", quote=cited_quote)
    quote._unit_citation = True
    return lean.LeanDraft(
        status="answered",
        missing_fields=[],
        evidence=[quote],
        claims=[lean.LeanClaim(text=claim, evidence=[1], entities=[])],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("fact", "unrelated"), EXAMPLES)
async def test_uncited_sibling_fact_cannot_enter_claim_support_context(
    monkeypatch, fact: str, unrelated: str,
):
    value = _unit_draft(claim=fact, cited_quote=unrelated)

    async def review(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        assert payload["request"]["sources"] == [
            {"source": 1, "document_name": None, "chunk_index": 0}
        ]
        assert payload["claim_evidence"] == [{
            "claim": 1,
            "evidence": [1],
        }]
        assert payload["draft"]["evidence"][0]["quote"] == unrelated
        assert "Resolve only that claim’s IDs" in messages[0]["content"]
        assert "Never use an ID that is not listed for this claim" in messages[0]["content"]
        assert "A shared ID is valid only when it is listed for this claim" in messages[0]["content"]
        return json.dumps({"supported": [False], "entity_mentions": [[]]})

    chat = AsyncMock(side_effect=review)
    monkeypatch.setattr(lean, "_chat", chat)

    result = await lean.review_lean_claims(
        planned(f"{unrelated}\n\n{fact}"), value,
    )

    assert result.supported == [False]
    chat.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("fact", "unrelated"), EXAMPLES)
async def test_exact_cited_unit_remains_available_to_support_reviewer(
    monkeypatch, fact: str, unrelated: str,
):
    value = _unit_draft(claim=fact, cited_quote=fact)

    async def review(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        bound = payload["claim_evidence"][0]["evidence"]
        assert [payload["draft"]["evidence"][item - 1]["quote"] for item in bound] == [fact]
        assert unrelated not in json.dumps(payload, ensure_ascii=False)
        return json.dumps({"supported": [True], "entity_mentions": [[]]})

    chat = AsyncMock(side_effect=review)
    monkeypatch.setattr(lean, "_chat", chat)

    result = await lean.review_lean_claims(
        planned(f"{fact}\n\n{unrelated}"), value,
    )

    assert result.supported == [True]
    chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_shared_unit_citations_use_one_copy_of_evidence(monkeypatch):
    fact1 = "Pump A operates at 12 bar in the primary loop."
    fact2 = "Pump A temperature threshold is 85 degrees Celsius."
    quote = lean.LeanQuote(source=1, span_id="s1.b1", quote=f"{fact1} {fact2}")
    quote._unit_citation = True
    draft = lean.LeanDraft(
        status="answered",
        missing_fields=[],
        evidence=[quote],
        claims=[
            lean.LeanClaim(text=fact1, evidence=[1], entities=[]),
            lean.LeanClaim(text=fact2, evidence=[1], entities=[]),
        ],
    )
    p = planned(f"{fact1} {fact2}")

    async def verify_tight(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        assert payload["draft"]["evidence"][0]["quote"] == f"{fact1} {fact2}"
        assert [item["evidence"] for item in payload["claim_evidence"]] == [[1], [1]]
        assert messages[-1]["content"].count(f"{fact1} {fact2}") == 1
        return json.dumps({"supported": [True, True], "entity_mentions": [[], []]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=verify_tight))
    result = await lean.review_lean_claims(p, draft)
    assert result.supported == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["Harbor", "Orchard"])
async def test_review_preserves_later_evidence_ids(monkeypatch, domain):
    quotes = [lean.LeanQuote(source=1, span_id=f"s1.b{index}",
                             quote=f"{domain} inspection record number {index}.")
              for index in range(1, 16)]
    for quote in quotes:
        quote._unit_citation = True
    draft = lean.LeanDraft(status="answered", missing_fields=[], evidence=quotes,
                           claims=[lean.LeanClaim(text=f"{domain} has inspection records.",
                                                 evidence=[9, 10, 15], entities=[])])

    async def verify(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        ids = payload["claim_evidence"][0]["evidence"]
        assert ids == [9, 10, 15]
        assert [payload["draft"]["evidence"][i - 1]["span_id"] for i in ids] == [
            "s1.b9", "s1.b10", "s1.b15"]
        return json.dumps({"supported": [True], "entity_mentions": [[]]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=verify))
    assert (await lean.review_lean_claims(planned("Synthetic inspection records."), draft)).supported == [True]
