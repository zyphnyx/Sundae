"""STRUCTURAL_SCOPE_DRIFT: synthetic laboratory and equipment documents."""
from dataclasses import replace
import json

import pytest

from app.services import lean_answer as lean
from app.services.answer_spec import AnswerShape, AnswerSpecification, RequestedField
from app.utils.query_intent import QueryIntent
from tests.test_lean_answer import planned
from tests.test_lean_generation_retry import _mock_generation_transport
from tests.test_lean_unit_citations import unit_review


EXAMPLES = [
    ("Article 241", "Disconnect power before cleaning the chamber."),
    ("Section 318", "Return borrowed equipment to the storage desk."),
]


def scope_plan(heading, body, intent, operation):
    p = planned(f"{heading}\n\n{body}", query=f"Explain {heading}.")
    classification = replace(p.plan.effective_classification, intent=intent)
    plan = replace(p.plan, classification=classification, effective_classification=classification,
                   answer_spec=AnswerSpecification(AnswerShape.SUMMARY, operation=operation,
                       requested_fields=(RequestedField("explanation", "Scoped content", True),)))
    return replace(p, plan=plan, locator_plan=plan.locator_plan)


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
@pytest.mark.parametrize("intent", [QueryIntent.SECTION_LOOKUP, QueryIntent.FACT_QA])
@pytest.mark.parametrize("operation", ["explain", "summarize"])
async def test_scoped_summary_uses_same_scoped_prompt_for_budget_and_generation(
    monkeypatch, heading, body, intent, operation,
):
    p = scope_plan(heading, body, intent, operation)
    budget_messages = []
    monkeypatch.setattr(lean, "_prompt_fits", lambda messages, reserve:
                        budget_messages.append(messages) is None)
    p = lean.prepare_lean_context(p)
    payload = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}, {"source": 1, "span_id": "s1.b2"}],
        "claims": [{"text": f"Under {heading}, {body}", "evidence": [1, 2], "entities": []}]})
    calls = _mock_generation_transport(monkeypatch, [{"message": {"content": payload}}])
    raw = await lean.generate_lean_response(p)
    prefix = budget_messages[0][0]["content"]
    assert "cite its heading unit AND the body units" in prefix
    assert "Summarize the document's substantive content" not in prefix
    assert calls[0]["messages"][0]["content"].startswith(prefix)
    result = await lean.finalize_lean_response(raw, p, review_fn=unit_review(True))
    assert result.answer and body in result.answer
    assert result.scope_complete and not result.partial


@pytest.mark.parametrize("heading,body", EXAMPLES)
def test_document_overview_with_section_emphasis_keeps_document_summary(heading, body):
    p = scope_plan(heading, body, QueryIntent.DOCUMENT_SUMMARY, "summarize")
    assert "Summarize the document's substantive content" in lean._generation_prompt(p)


def test_scoped_table_keeps_measurement_and_locator_requirements():
    p = scope_plan("Article 241", "[Table row 1] Capacity: 8 litres", QueryIntent.SECTION_LOOKUP, "explain")
    prompt = lean._generation_prompt(p)
    assert "measurement unit or scaling factor" in prompt
    assert "cite its heading unit and the body units" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body", EXAMPLES)
async def test_source_filename_still_cannot_become_a_supported_entity(heading, body):
    p = scope_plan(heading, body, QueryIntent.SECTION_LOOKUP, "explain")
    raw = json.dumps({"status": "answered", "missing_fields": [],
        "evidence": [{"source": 1, "span_id": "s1.b1"}, {"source": 1, "span_id": "s1.b2"}],
        "claims": [{"text": f"In synthetic-source.pdf, {body}", "evidence": [1, 2],
                    "entities": ["synthetic-source.pdf"]}]})
    review = unit_review(True)
    result = await lean.finalize_lean_response(raw, p, review_fn=review)
    assert result.rejection_reason == "lean_unsupported_entity"
    review.assert_not_awaited()
