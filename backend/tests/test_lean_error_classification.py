"""Model availability is distinct from the verified-answer budget."""
import pytest
from unittest.mock import AsyncMock

from app.services import grounded_answer as grounded, lean_answer as lean
from app.services.llm_generator import FALLBACK_MESSAGE
from app.services.answer_outcome import AnswerOutcome
from app.services.answer_presentation import lean_error_message, answer_message
from tests.test_lean_answer import planned, draft


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["lean_prompt_budget_exceeded", "lean_output_truncated"])
@pytest.mark.parametrize("stage", ["generation", "review"])
async def test_budget_failures_have_a_specific_response(monkeypatch, code, stage):
    source = "Pump capacity is 2 litres."
    trace = {}
    if stage == "generation":
        trace.update(lean_error="generation_failed", lean_error_code=code)
        raw = ""
    else:
        monkeypatch.setattr(lean, "review_lean_claims", AsyncMock(side_effect=ValueError(code)))
        raw = draft(source, source)
    result = await grounded.finalize_response_for_path(raw, planned(source), generation_trace=trace)
    assert result.answer == lean_error_message(code, "Pump capacity")
    assert not result.parent_chunks
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR


@pytest.mark.asyncio
async def test_generation_service_failure_remains_retryable():
    result = await grounded.finalize_response_for_path("", planned("Source."),
        generation_trace={"lean_error": "generation_failed"})
    assert result.answer == answer_message("system", "Source")
    assert result.outcome is AnswerOutcome.SYSTEM_ERROR
