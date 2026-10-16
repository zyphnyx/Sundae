"""CLAIM_LENGTH_VIOLATION: independent depot/orchard rules, offline only."""
import asyncio
from copy import deepcopy
import json

import pytest
from pydantic import ValidationError

from app.services import lean_answer as lean
from app.services.lean_verification import LeanDraft, normalize_span_payload
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


def example(domain="Harbor", count=10):
    rules = [
        f"{domain} procedure {i} requires the access officer to inspect the entry log, "
        "confirm the visitor permit, retain the signed checklist, and keep the gate closed "
        "until the scheduled maintenance inspection has been completed."
        for i in range(1, count + 1)
    ]
    p = planned(*rules, query="List the required access procedures.")
    oversized = {"claims": [{"text": " ".join(rules), "entities": [domain],
                  "spans": [f"s{i}.b1" for i in range(1, count + 1)]}],
                 "status": "answered", "missing_fields": []}
    decomposed = {"claims": [{"text": rule, "entities": [domain], "spans": [f"s{i}.b1"]}
                             for i, rule in enumerate(rules, 1)],
                  "status": "answered", "missing_fields": []}
    assert len(oversized["claims"][0]["text"]) > 2000
    return p, rules, oversized, decomposed


def response(payload, finish="stop"):
    return {"message": {"content": payload if isinstance(payload, str) else json.dumps(payload)},
            "done_reason": finish}


@pytest.mark.asyncio
@pytest.mark.parametrize("domain,count", [("Harbor", 10), ("Orchard", 11)])
async def test_length_retry_decomposes_all_rules_and_runs_unchanged_verification(monkeypatch, domain, count):
    p, rules, oversized, decomposed = example(domain, count)
    monkeypatch.setattr(lean, "get_settings", lambda s=lean.get_settings().model_copy(
        update={"rag_lean_max_claims": 20}): s)
    calls = _mock_generation_transport(monkeypatch, [response(oversized), response(decomposed)])
    trace = {}
    raw = await lean.generate_lean_response(p, trace=trace)
    assert len(calls) == 2
    assert calls[1]["messages"][-1]["content"] == lean._LENGTH_REGENERATION_INSTRUCTION
    # Sources remain identical; the overflowing draft is not echoed or trimmed.
    assert calls[0]["messages"][1] == calls[1]["messages"][1]
    assert json.dumps(oversized) not in json.dumps(calls[1]["messages"])
    assert trace["lean_retry"] == {"attempts": 1, "reason": "length_violation", "recovered": True}
    assert len(trace["_lean_private_generation"]) == 2
    assert json.loads(trace["_lean_private_generation"][0]["output"]) == oversized
    assert trace["_lean_private_protocol_errors"][0]["errors"][0]["type"] == "string_too_long"
    draft = LeanDraft.model_validate(json.loads(raw))
    assert [c.text for c in draft.claims] == rules
    assert all(len(c.text) <= 2000 for c in draft.claims)
    assert calls[1]["format"]["properties"]["claims"]["maxItems"] == 20
    review = unit_review(*([True] * count))
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    review.assert_awaited_once()
    assert result.answer and all(rule in result.answer for rule in rules)
    assert result.grounded and result.citation_valid and not result.dropped
    assert result.semantic_reviewed


@pytest.mark.parametrize("bad", ["dangling_index", "source_outside_parents", "unknown_unit",
                                  "wrong_unit_source", "other_schema_error", "broken_json"])
@pytest.mark.asyncio
async def test_length_plus_other_invalid_fields_never_gets_a_length_retry(monkeypatch, bad):
    p, _, oversized, _ = example()
    if bad == "dangling_index":
        oversized["claims"][0].pop("spans")
        oversized["evidence"] = [{"source": 1, "span_id": "s1.b1"}]
        oversized["claims"][0]["evidence"] = [2]
    elif bad == "source_outside_parents":
        oversized["claims"][0].pop("spans")
        oversized["evidence"] = [{"source": 40, "span_id": "s1.b1"}]
        oversized["claims"][0]["evidence"] = [1]
    elif bad == "unknown_unit":
        oversized["claims"][0]["spans"] = ["s1.b999"]
    elif bad == "wrong_unit_source":
        oversized["claims"][0].pop("spans")
        oversized["evidence"] = [{"source": 2, "span_id": "s1.b1"}]
        oversized["claims"][0]["evidence"] = [1]
    elif bad == "other_schema_error":
        oversized["status"] = "invented-status"
    payload = "{not valid JSON with an invalid reference" if bad == "broken_json" else oversized
    calls = _mock_generation_transport(monkeypatch, [response(payload)])
    trace = {}
    assert await lean.generate_lean_response(p, trace=trace) == ""
    assert len(calls) == 1 and trace["lean_retry"]["attempts"] == 0
    assert trace["lean_final_error"]["stage"] == "generation"


@pytest.mark.parametrize("second", ["still_long", "bad_reference", "broken_json", "truncated"])
@pytest.mark.asyncio
async def test_length_retry_failure_never_receives_a_third_call(monkeypatch, second):
    p, _, oversized, valid = example()
    retry = deepcopy(oversized if second == "still_long" else valid)
    if second == "bad_reference":
        retry["claims"][0]["spans"] = ["s1.b999"]
    calls = _mock_generation_transport(monkeypatch, [response(oversized),
        response("{broken" if second == "broken_json" else retry,
                 "length" if second == "truncated" else "stop")])
    trace = {}
    assert await lean.generate_lean_response(p, trace=trace) == ""
    assert len(calls) == 2
    assert trace["lean_retry"] == {"attempts": 1, "reason": "length_violation", "recovered": False}


@pytest.mark.asyncio
async def test_truncation_then_overlong_claim_has_no_additional_retry(monkeypatch):
    p, _, oversized, _ = example()
    calls = _mock_generation_transport(monkeypatch, [response("{cut", "length"), response(oversized)])
    trace = {}
    assert await lean.generate_lean_response(p, trace=trace) == ""
    assert len(calls) == 2 and trace["lean_retry"]["reason"] == "truncation"
    assert not trace["lean_retry"]["recovered"]


@pytest.mark.asyncio
async def test_length_retry_and_first_attempt_share_the_deadline(monkeypatch):
    p, _, oversized, _ = example()

    async def delayed():
        await asyncio.sleep(.05)
        return response("unreachable")

    calls = _mock_generation_transport(monkeypatch, [response(oversized), delayed])
    monkeypatch.setattr(lean, "_LEAN_GENERATION_TIMEOUT_SECONDS", .01)
    trace = {}
    assert await lean.generate_lean_response(p, trace=trace) == ""
    assert len(calls) == 2 and trace["lean_error_code"] == "lean_generation_timeout"


@pytest.mark.asyncio
async def test_unsupported_decomposed_claim_still_fails_deterministic_grounding(monkeypatch):
    p, rules, oversized, valid = example()
    valid["claims"][0]["text"] = rules[0].replace("procedure 1 ", "procedure 99 ")
    _mock_generation_transport(monkeypatch, [response(oversized), response(valid)])
    raw = await lean.generate_lean_response(p)
    review = unit_review(*([True] * (len(rules) - 1)))
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert "unsupported_number" in [why for _, why in result.dropped]
    assert not result.answer or "procedure 99" not in result.answer


@pytest.mark.parametrize("limit", [3, 12, 20])
def test_decoder_claim_count_respects_the_configured_server_limit(monkeypatch, limit):
    monkeypatch.setattr(lean, "get_settings", lambda s=lean.get_settings().model_copy(
        update={"rag_lean_max_claims": limit}): s)
    schema = lean._generation_schema(unit_ids=("s1.b1",), direct_spans=True)
    assert schema["properties"]["claims"]["maxItems"] == limit
    assert "2000 characters" in lean._GENERATION_PROMPT


def test_text_gate_is_unchanged_and_normalizer_does_not_shorten_the_draft():
    p, _, oversized, _ = example()
    spans = lean.catalog_source_spans(p.rag_result.parent_chunks)
    normalized = normalize_span_payload(oversized, spans)
    assert normalized["claims"][0]["text"] == oversized["claims"][0]["text"]
    with pytest.raises(ValidationError, match="at most 2000"):
        LeanDraft.model_validate(normalized)
