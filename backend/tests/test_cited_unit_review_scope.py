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


@pytest.mark.asyncio
async def test_shared_unit_citations_prune_duplicate_draft_evidence_when_tight(monkeypatch):
    """When multiple claims cite shared units and budget is tight, prune duplicate draft evidence."""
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

    # Measure unpruned prompt tokens with plenty of headroom
    captured_messages = []
    async def capture(messages, _schema, **_kwargs):
        captured_messages.append(messages)
        return json.dumps({"supported": [True, True], "entity_mentions": [[], []]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=capture))
    await lean.review_lean_claims(p, draft)
    roomy_tokens = lean._estimated_prompt_tokens(captured_messages[0])

    # Now constrain context window so unpruned prompt would fail min_review_tokens
    min_review = 256 + 40 * 2  # 336
    # Set context limit tighter than unpruned prompt + min_review, but spacious enough once duplicate quote is pruned
    from types import SimpleNamespace
    tight_limit = roomy_tokens + min_review - 10
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(ollama_num_ctx=tight_limit))

    async def verify_tight(messages, _schema, **_kwargs):
        payload = json.loads(messages[-1]["content"])
        # In draft view evidence, quote was pruned as derived duplicate
        assert "quote" not in payload["draft"]["evidence"][0]
        # In claim_evidence, both claims preserve the complete quote
        assert payload["claim_evidence"][0]["evidence"][0]["quote"] == f"{fact1} {fact2}"
        assert payload["claim_evidence"][1]["evidence"][0]["quote"] == f"{fact1} {fact2}"
        return json.dumps({"supported": [True, True], "entity_mentions": [[], []]})

    monkeypatch.setattr(lean, "_chat", AsyncMock(side_effect=verify_tight))
    result = await lean.review_lean_claims(p, draft)
    assert result.supported == [True, True]
