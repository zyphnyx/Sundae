"""Synthetic context limits for bounded lean protocol repair."""

import json
from types import SimpleNamespace

import pytest

from app.services import lean_answer as lean
from tests.test_lean_generation_retry import (
    _count_draft,
    _mock_generation_transport,
    _strict_count_plan,
)


def _repeat_to_size(text: str, size: int) -> str:
    return (text * (size // len(text) + 1))[:size]


@pytest.mark.parametrize(
    ("fact", "filler", "query", "claim", "items"),
    [
        (
            "Approved warehouse bins: Amber, Birch, Cedar.",
            "Warehouse handling controls apply to every inspected aisle. ",
            "How many approved warehouse bins are listed?",
            "There are 3 approved warehouse bins.",
            ["Amber", "Birch", "Cedar"],
        ),
        (
            "Validated laboratory markers: cobalt, neon.",
            "Laboratory handling controls apply to every retained sample. ",
            "How many validated laboratory markers are listed?",
            "There are 2 validated laboratory markers.",
            ["cobalt", "neon"],
        ),
    ],
    ids=["warehouse", "laboratory"],
)
@pytest.mark.asyncio
async def test_retained_near_limit_parent_and_protocol_retry_each_fit_context(
    monkeypatch,
    fact,
    filler,
    query,
    claim,
    items,
):
    source = fact + "\n\n" + _repeat_to_size(filler, 9_000 - len(fact) - 2)
    candidate = _strict_count_plan(source, query)
    base_settings = lean.get_settings()
    settings = SimpleNamespace(
        ollama_num_ctx=8192,
        rag_lean_output_tokens=2048,
        rag_lean_max_claims=base_settings.rag_lean_max_claims,
        ollama_base_url=base_settings.ollama_base_url,
        llm_model=base_settings.llm_model,
    )
    monkeypatch.setattr(lean, "get_settings", lambda: settings)
    bounded = lean.prepare_lean_context(candidate)
    malformed = _count_draft(
        quote=fact,
        claim=claim,
        items=items,
        reference=0,
    )
    repaired = _count_draft(
        quote=fact,
        claim=claim,
        items=items,
        reference=1,
    )
    calls = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": malformed}, "done_reason": "stop"},
            {"message": {"content": repaired}, "done_reason": "stop"},
        ],
    )

    raw = await lean.generate_lean_response(bounded)

    assert [parent.id for parent in bounded.rag_result.parent_chunks] == ["p0"]
    assert bounded.rag_result.context_omitted_parent_ids == ()
    assert json.loads(raw)["claims"][0]["text"] == claim
    assert len(calls) == 2
    for call in calls:
        requested_output = call["options"]["num_predict"]
        assert requested_output >= 128
        assert (
            lean._estimated_prompt_tokens(call["messages"]) + requested_output
            <= call["options"]["num_ctx"]
        )
