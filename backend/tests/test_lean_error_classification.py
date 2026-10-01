"""Model availability is distinct from the verified-answer budget."""
import pytest
from unittest.mock import AsyncMock

from app.services import grounded_answer as grounded, lean_answer as lean
from app.services.llm_generator import FALLBACK_MESSAGE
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
    assert result.answer == grounded.LEAN_ANSWER_TOO_LONG_MESSAGE
    assert not result.parent_chunks


@pytest.mark.asyncio
async def test_generation_service_failure_remains_retryable():
    result = await grounded.finalize_response_for_path("", planned("Source."),
        generation_trace={"lean_error": "generation_failed"})
    assert result.answer == FALLBACK_MESSAGE
