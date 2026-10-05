"""Synthetic coverage for lean prompt-capacity recovery.

These cases exercise generic warehouse and laboratory prose only.  They verify
selection and prompt structure, not live tokenizer calibration or answer quality.
"""

import json
from types import SimpleNamespace

import pytest

from app.services import lean_answer as lean
from app.services import grounded_answer as grounded
from app.services.evidence_slots import RepairTrace
from app.services.grounded_answer import grounded_trace_metadata
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import (
    _count_draft,
    _mock_generation_transport,
    _strict_count_plan,
)


def _repeat_to_size(text: str, size: int) -> str:
    return (text * (size // len(text) + 1))[:size]


def test_model_payload_omits_server_owned_catalog_and_provenance():
    candidate = planned(
        "Warehouse shelf Amber is approved.\n\nWarehouse shelf Birch is pending.",
        query="Which warehouse shelf is approved?",
    )

    payload = json.loads(lean._user_payload(candidate, candidate.rag_result.parent_chunks))

    assert "source_spans" not in payload
    assert not {
        "parent_id",
        "document_id",
        "page_start",
        "page_end",
        "ingestion_run_id",
        "source_start_offset",
        "source_end_offset",
        "ownership",
    }.intersection(payload["sources"][0])
    assert payload["sources"][0]["source"] == 1
    assert payload["sources"][0]["text"].startswith("Warehouse shelf Amber")

    trace = {}
    lean._record_private_context(candidate, trace)
    assert trace["_lean_private_evidence"]["source_spans"]
    assert trace["_lean_private_evidence"]["sources"][0]["parent_id"] == "p0"


@pytest.mark.parametrize(
    ("query", "sentence"),
    [
        (
            "Which warehouse bins passed the inventory check?",
            "Warehouse inventory check: bins Amber, Birch, and Cedar passed. ",
        ),
        (
            "Which laboratory markers passed validation?",
            "Laboratory validation: markers cobalt, neon, and argon passed. ",
        ),
    ],
    ids=["warehouse", "laboratory"],
)
def test_ctx8192_output2048_keeps_complete_useful_chunk(monkeypatch, query, sentence):
    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: SimpleNamespace(ollama_num_ctx=8192, rag_lean_output_tokens=2048),
    )
    source = _repeat_to_size(sentence, 9_000)
    candidate = planned(source, query=query)

    bounded = lean.prepare_lean_context(candidate)

    assert [parent.id for parent in bounded.rag_result.parent_chunks] == ["p0"]
    assert bounded.rag_result.surviving_texts == [source]
    assert bounded.rag_result.context_omitted_parent_ids == ()
    assert bounded.rag_result.context_budget_status == "within_budget"
    messages = [
        {"role": "system", "content": lean._GENERATION_PROMPT},
        {"role": "user", "content": lean._user_payload(bounded, bounded.rag_result.parent_chunks)},
    ]
    assert lean._prompt_fits(messages, 2048)


def test_oversized_complete_chunk_is_omitted_with_explicit_telemetry(monkeypatch):
    monkeypatch.setattr(
        lean,
        "get_settings",
        lambda: SimpleNamespace(ollama_num_ctx=8192, rag_lean_output_tokens=2048),
    )
    candidate = planned(
        _repeat_to_size("Oversized warehouse appendix with no safe split point. ", 60_000),
        query="What does the warehouse appendix authorize?",
    )

    bounded = lean.prepare_lean_context(candidate)
    trace = {}
    lean._record_private_context(bounded, trace)
    public = grounded_trace_metadata(
        bounded,
        claim_answer=None,
        repair_trace=RepairTrace(),
        generation_trace=trace,
    )

    assert bounded.rag_result.parent_chunks == []
    assert bounded.rag_result.context_chars_used == 0
    assert bounded.rag_result.context_budget_status == "lean_whole_units_selected"
    assert bounded.rag_result.context_omitted_parent_ids == ("p0",)
    assert trace["_lean_private_evidence"]["selected_parent_ids"] == []
    assert trace["_lean_private_evidence"]["omitted_parent_ids"] == ["p0"]
    assert public["lean_context_omitted_count"] == 1
    assert public["lean_context_selected_count"] == 0
    assert public["lean_context_budget_status"] == "lean_whole_units_selected"
    assert "parent_id" not in json.dumps(public["lean_budget"])


@pytest.mark.asyncio
async def test_empty_budget_is_distinct_from_absent_retrieval(monkeypatch):
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        ollama_num_ctx=8192, rag_lean_output_tokens=2048,
    ))
    oversized = planned(_repeat_to_size("Warehouse retained appendix. ", 60_000))
    bounded = lean.prepare_lean_context(oversized)
    trace = {}
    raw = await lean.generate_lean_response(bounded, trace=trace)
    result = await grounded.finalize_response_for_path(raw, bounded, generation_trace=trace)
    assert result.rejection_reason == "lean_context_budget_empty"
    from app.services.answer_presentation import answer_message
    assert result.answer == answer_message("generation_capacity", oversized.plan.standalone_query)
    assert result.outcome.value == "SYSTEM_ERROR"

    empty = planned()
    trace = {}
    raw = await lean.generate_lean_response(empty, trace=trace)
    result = await grounded.finalize_response_for_path(raw, empty, generation_trace=trace)
    assert result.answer == answer_message("refused", empty.plan.standalone_query)
    assert "lean_error_code" not in trace


@pytest.mark.asyncio
async def test_actual_call_reduces_output_to_available_window(monkeypatch):
    monkeypatch.setattr(lean, "get_settings", lambda: SimpleNamespace(
        ollama_num_ctx=8192, ollama_base_url="http://localhost:11434", llm_model="offline-model",
    ))
    monkeypatch.setattr(lean, "_estimated_prompt_tokens", lambda messages: 7000)
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": "{}"}}])
    trace = {}
    await lean._chat_completion([], {}, output_tokens=2048, trace=trace, stage="review")
    assert calls[0]["options"]["num_predict"] == 1192
    assert trace["lean_ollama"][0]["budget_limited"] is True
    assert trace["lean_ollama"][0]["available_output_tokens"] == 1192


@pytest.mark.asyncio
async def test_protocol_repair_uses_compact_prompt_without_repeating_generation_envelope(monkeypatch):
    source = "Validated laboratory markers: cobalt, neon."
    malformed = _count_draft(
        quote=source,
        claim="There are 2 validated laboratory markers.",
        items=["cobalt", "neon"],
        reference=0,
    )
    repaired = _count_draft(
        quote=source,
        claim="There are 2 validated laboratory markers.",
        items=["cobalt", "neon"],
        reference=1,
    )
    calls = _mock_generation_transport(
        monkeypatch,
        [
            {"message": {"content": malformed}, "done_reason": "stop"},
            {"message": {"content": repaired}, "done_reason": "stop"},
        ],
    )

    raw = await lean.generate_lean_response(
        _strict_count_plan(source, "How many validated laboratory markers are listed?"),
    )

    assert raw == repaired
    assert len(calls) == 2
    repair_messages = calls[1]["messages"]
    contents = [message["content"] for message in repair_messages]
    assert lean._GENERATION_PROMPT not in contents
    assert any(malformed in content for content in contents)
    assert any(source in content for content in contents)
    assert all("source_spans" not in content for content in contents)
