"""SUMMARY_UNIT_LINKING: independent orchard and observatory examples."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ("The orchard guide explains seasonal tree care.", "Training covers pruning and irrigation.",
     "The workshop lasts 9 weeks.", "The workshop costs 7.25 credits."),
    ("The observatory booklet describes public observing sessions.", "Sessions cover telescope safety and sky observation.",
     "The programme lasts 11 evenings.", "The programme costs 8.75 credits."),
]


def summary_plan(source):
    p = planned(source, query="Briefly summarize the document's purpose and main points.")
    return replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(
        AnswerShape.SUMMARY, operation="summarize",
        requested_fields=(RequestedField("summary", "Document overview", required=True),))))


def summary_payload(parts):
    return json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": f"s1.b{i}"} for i in range(1, 5)],
        "claims": [{"text": part, "evidence": [i], "entities": []}
                   for i, part in enumerate(parts, 1)]})


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", EXAMPLES)
async def test_summary_generation_allows_all_needed_units_from_one_source(monkeypatch, parts):
    p = summary_plan("\n\n".join(parts))
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": summary_payload(parts)}}])
    raw = await lean.generate_lean_response(p)
    assert raw and len(calls) == 1
    prompt = calls[0]["messages"][0]["content"]
    assert "at most ONE unit per cited source" not in prompt
    assert next(iter(calls[0]["format"]["properties"])) == "claims"
    request = json.loads(calls[0]["messages"][1]["content"])
    assert [u["text"] for u in request["sources"][0]["units"]] == list(parts)
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True, True, True, True))
    assert result.answer and all(part in result.answer for part in parts)
    assert result.grounded and result.scope_complete and not result.refused


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", EXAMPLES)
async def test_incorrect_summary_number_links_still_fail_without_parent_widening(parts):
    p = summary_plan("\n\n".join(parts))
    raw = json.loads(summary_payload(parts))
    raw["claims"][2]["evidence"] = [1]
    raw["claims"][3]["evidence"] = [1]
    review = unit_review(True, True)
    result = await lean.finalize_lean_response(json.dumps(raw), p, review_fn=review)
    assert result.answer and parts[0] in result.answer and parts[1] in result.answer
    assert parts[2] not in result.answer and parts[3] not in result.answer
    assert [reason for _, reason in result.dropped] == ["unsupported_number", "unsupported_number"]
    assert result.partial
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", [AnswerShape.SCALAR, AnswerShape.RECORDS])
async def test_non_summary_generation_keeps_existing_prompt(monkeypatch, shape):
    source = "The orchard workshop permits 9 visitors."
    p = planned(source)
    p = replace(p, plan=replace(p.plan, answer_spec=AnswerSpecification(shape)))
    payload = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": source, "evidence": [1], "entities": []}]})
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": payload}}])
    assert await lean.generate_lean_response(p)
    assert calls[0]["messages"][0]["content"] == lean._generation_prompt(p)
    assert calls[0]["messages"][0]["content"].startswith(lean._GENERATION_PROMPT)
    assert next(iter(calls[0]["format"]["properties"])) == "claims"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,translation", [
    ("The orchard guide explains tree care.", "เอกสารอธิบายวิธีการดูแลต้นไม้"),
    ("The observatory booklet describes sky observation.", "เอกสารอธิบายวิธีการสังเกตท้องฟ้า"),
])
async def test_translated_common_nouns_need_no_invented_named_entity(source, translation):
    p = summary_plan(source)
    raw = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": translation, "evidence": [1], "entities": []}]})
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer and translation in result.answer and result.grounded
    review.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", EXAMPLES)
async def test_first_summary_unit_can_prove_a_numeric_fact(monkeypatch, parts):
    source = parts[-1]
    p = summary_plan(source)
    raw = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": source, "evidence": [1], "entities": []}]})
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": raw}}])
    generated = await lean.generate_lean_response(p)
    assert "(such as b1)" not in calls[0]["messages"][0]["content"]
    result = await lean.finalize_lean_response(generated, p, review_fn=unit_review(True))
    assert result.answer and source in result.answer and result.grounded


@pytest.mark.asyncio
@pytest.mark.parametrize("notice", ["Prepared by Nora in 2031.", "Prepared by Amina in 2033."])
async def test_supported_publication_metadata_does_not_bypass_summary_satisfaction(notice):
    p = summary_plan(notice)
    raw = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}],
        "claims": [{"text": notice, "evidence": [1], "entities": []}]})
    review = unit_review(True)
    review.return_value.query_satisfied = False
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.answer is None and result.rejection_reason == "lean_query_unsatisfied"
    review.assert_awaited_once()
