"""Synthetic context limits for the bounded lean protocol retry."""

import json
import math
from types import SimpleNamespace

import pytest

from app.services import lean_answer as lean
from tests.test_lean_answer import planned


def _near_limit_candidate(token: str, domain: str):
    quote = (f"{token} " * 950).strip()
    malformed = json.dumps({
        "evidence": [{"source": 1, "span_id": "s1.b1", "quote": quote}],
        "claims": [{"text": f"{token} is authorized.", "evidence": [0]}],
        "status": "answered",
        "missing_fields": [],
    })
    old_reserve = max(2048 + 1024, math.ceil(2048 * 1.7) + 256)
    for padding in range(0, 20_001, 100):
        source = quote + (f" {domain} context." * padding)
        candidate = planned(source, query=f"Is {token} authorized for {domain}?")
        request = lean._user_payload(candidate, candidate.rag_result.parent_chunks)
        base = [
            {"role": "system", "content": lean._GENERATION_PROMPT},
            {"role": "user", "content": request},
        ]
        repair = [
            *base,
            {"role": "assistant", "content": malformed},
            {"role": "user", "content": lean._PROTOCOL_REPAIR_INSTRUCTION},
        ]
        if (
            lean._estimated_prompt_tokens(base) + old_reserve <= 8000
            and not lean._prompt_fits(repair, 2048)
        ):
            return candidate, base, repair
    raise AssertionError("failed to build near-limit synthetic context")


@pytest.mark.parametrize(
    ("token", "domain"),
    [
        ("Quartz", "greenhouse calibration"),
        ("Indigo", "harbor inspection"),
    ],
)
def test_context_selection_reserves_complete_protocol_retry_envelope(
    monkeypatch,
    token,
    domain,
):
    settings = SimpleNamespace(ollama_num_ctx=8000, rag_lean_output_tokens=2048)
    monkeypatch.setattr(lean, "get_settings", lambda: settings)
    candidate, base, repair = _near_limit_candidate(token, domain)

    assert lean._estimated_prompt_tokens(base) + 3738 <= settings.ollama_num_ctx
    assert not lean._prompt_fits(repair, settings.rag_lean_output_tokens)

    bounded = lean.prepare_lean_context(candidate)

    assert bounded.rag_result.parent_chunks == []
    assert bounded.rag_result.context_omitted_parent_ids == ("p0",)
    assert bounded.rag_result.context_budget_status == "lean_whole_units_selected"
