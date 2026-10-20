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
            "text": fact,
            "evidence": [{
                "evidence": 1,
                "source": 1,
                "span_id": "s1.b1",
                "quote": unrelated,
            }],
        }]
        assert "use ONLY the evidence objects inside claim_evidence" in messages[0]["content"]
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
        assert [item["quote"] for item in bound] == [fact]
        assert unrelated not in json.dumps(payload, ensure_ascii=False)
        return json.dumps({"supported": [True], "entity_mentions": [[]]})

    chat = AsyncMock(side_effect=review)
    monkeypatch.setattr(lean, "_chat", chat)

    result = await lean.review_lean_claims(
        planned(f"{fact}\n\n{unrelated}"), value,
    )

    assert result.supported == [True]
    chat.assert_awaited_once()
