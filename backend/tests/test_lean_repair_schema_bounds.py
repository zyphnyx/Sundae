"""A protocol retry's decoder uses the frozen draft's address/count bounds."""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator
import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned, reviewer
from tests.test_lean_unit_citations import unit_review
from tests.test_lean_generation_retry import _mock_generation_transport


@pytest.mark.asyncio
@pytest.mark.parametrize("source_number,proof,question", [
    (8, "North dock crane speed is 4 metres per second.", "What is the north dock crane speed?"),
    (11, "Orchard soil acidity is pH 6.", "What is the orchard soil acidity?"),
])
async def test_protocol_retry_schema_rejects_source_number_used_as_quote_index(
    monkeypatch, source_number, proof, question,
):
    first_quote = "Inspection records were approved."
    texts = [first_quote, *["Unrelated inspection notes." for _ in range(source_number - 2)], proof]
    value = {"evidence": [{"source": 1, "span_id": 's1.b1'},
                          {"source": source_number, "span_id": f's{source_number}.b1'}],
             "claims": [{"text": proof, "evidence": [source_number], "entities": []}],
             "status": "answered", "missing_fields": []}
    corrected = deepcopy(value)
    corrected["claims"][0]["evidence"] = [2]
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(value)}, "done_reason": "stop"},
        {"message": {"content": json.dumps(corrected)}, "done_reason": "stop"},
    ])
    trace = {}
    raw = await lean.generate_lean_response(planned(*texts, query=question), trace=trace)
    assert len(calls) == 2
    canonical = json.loads(raw)
    assert [item['span_id'] for item in canonical["evidence"]] == ["s1.b1", f"s{source_number}.b1"]
    assert canonical == corrected
    assert trace["lean_retry"]["attempts"] == 1 and trace["lean_retry"]["recovered"]
    initial = Draft202012Validator(calls[0]["format"])
    retry = Draft202012Validator(calls[1]["format"])
    direct = {"claims": [{"text": proof, "spans": [f"s{source_number}.b1"], "entities": []}],
              "status": "answered", "missing_fields": []}
    assert initial.is_valid(direct), "New generation decodes catalog IDs directly"
    # Legacy payloads remain accepted by the parser and bounded repair above.
    assert not initial.is_valid(value), "New generation no longer decodes integer claim references"
    assert not retry.is_valid(value), "Repair must not permit source numbers outside the frozen evidence array"
    assert retry.is_valid(corrected)
    assert calls[0]["format"] != calls[1]["format"]
    accepted = await lean.finalize_lean_response(raw, planned(*texts, query=question), review_fn=unit_review(True))
    assert accepted.answer is not None and proof in accepted.answer
    wrongly_linked = deepcopy(corrected)
    wrongly_linked["claims"][0]["evidence"] = [1]
    review = reviewer(True)
    refused = await lean.finalize_lean_response(json.dumps(wrongly_linked), planned(*texts, query=question), review_fn=review)
    assert refused.answer is None and refused.rejection_reason == "lean_unsupported_number"
    review.assert_not_awaited()
    for field in ("evidence", "claims"):
        assert calls[1]["format"]["properties"][field]["minItems"] == len(value[field])
        assert calls[1]["format"]["properties"][field]["maxItems"] == len(value[field])
    # Array-count changes cannot be decoded as an address-only repair.
    expanded = deepcopy(corrected)
    expanded["evidence"].append({"source": source_number, "span_id": f's{source_number}.b1'})
    assert not retry.is_valid(expanded)
    expanded = deepcopy(corrected)
    expanded["claims"].append(deepcopy(corrected["claims"][0]))
    assert not retry.is_valid(expanded)


@pytest.mark.asyncio
async def test_invalid_repair_response_still_fails_closed_even_if_decoder_ignores_bounds(monkeypatch):
    value = {"evidence": [{"source": 1, "quote": "Harbor crane speed is 4 metres per second."}],
             "claims": [{"text": "Harbor crane speed is 4 metres per second.", "evidence": [9]}],
             "status": "answered", "missing_fields": []}
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(value)}, "done_reason": "stop"},
        {"message": {"content": json.dumps(value)}, "done_reason": "stop"},
    ])
    trace = {}
    assert await lean.generate_lean_response(planned(value["evidence"][0]["quote"]), trace=trace) == ""
    assert len(calls) == 2 and trace["lean_retry"]["attempts"] == 1
    assert trace["lean_error_code"] == "lean_invalid_reference_protocol"


@pytest.mark.asyncio
async def test_no_quote_draft_has_no_fact_preserving_address_repair(monkeypatch):
    value = {"evidence": [], "claims": [{"text": "Harbor permit is approved.", "evidence": [1]}],
             "status": "answered", "missing_fields": []}
    calls = _mock_generation_transport(monkeypatch, [
        {"message": {"content": json.dumps(value)}, "done_reason": "stop"},
        {"message": {"content": json.dumps(value)}, "done_reason": "stop"},
    ])
    trace = {}
    assert await lean.generate_lean_response(planned("Harbor permit requires review."), trace=trace) == ""
    assert len(calls) == 1 and trace["lean_retry"]["attempts"] == 0
    assert trace["lean_error_code"] == "lean_invalid_reference_protocol"
